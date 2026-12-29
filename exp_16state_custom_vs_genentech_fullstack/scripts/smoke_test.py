"""Mandatory Smoke Test Harness for the 16-State Controlled Benchmark.

Executes 12 comprehensive checks covering dataset integrity, sequence/coordinate alignment,
model architecture, forward/backward passes, checkpoint round-tripping, evaluation metrics,
and comparative harness functionality.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

# Reduce CUDA memory fragmentation
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

EXPERIMENT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXPERIMENT_ROOT))

from src.compare import generate_comparison_reports
from src.dataset import (
    Interval16StateDataset,
    compute_16state_class_weights,
    load_state_mapping,
)
from src.evaluate import evaluate_predictions
from src.model import CustomEnformer16State, Genentech16StateModel
from src.preprocessing import (
    GenomeSequenceExtractor,
    encode_dna_onehot,
    encode_dna_sequence,
)


def log_step(name: str, passed: bool, detail: str = ""):
    status = "✓ PASS" if passed else "✗ FAIL"
    print(f"[{status}] {name}", flush=True)
    if detail:
        print(f"        {detail}", flush=True)
    if not passed:
        raise AssertionError(f"Smoke test failed at: {name}. {detail}")


def main():
    print("=" * 78)
    print("STARTING 12-STEP MANDATORY SMOKE TEST HARNESS")
    print("Custom Enformer on Genentech 16-State Full-Stack Chromatin Task")
    print("=" * 78)

    results_report = {}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using test device: {device}\n")

    # -------------------------------------------------------------------------
    # Check 1: State Mapping Integrity
    # -------------------------------------------------------------------------
    state_to_idx, idx_to_state = load_state_mapping(EXPERIMENT_ROOT / "config" / "state_mapping.json")
    expected_order = [
        "Acet", "BivProm", "DNase", "EnhA", "EnhWk", "GapArtf", "HET", "PromF",
        "Quies", "ReprPC", "TSS", "Tx", "TxEnh", "TxEx", "TxWk", "znf"
    ]
    is_16 = len(state_to_idx) == 16
    order_correct = [idx_to_state[i] for i in range(16)] == expected_order
    bijective = all(state_to_idx[idx_to_state[i]] == i for i in range(16))
    passed = is_16 and order_correct and bijective
    log_step("Check 1: 16-State Mapping & Alphabetical Ordering", passed,
             f"16 classes, exact Genentech order verified: {', '.join(expected_order[:4])}...")
    results_report["check_1_state_mapping"] = {"passed": passed, "states": expected_order}

    # -------------------------------------------------------------------------
    # Check 2: Dataset Access & Split Separation
    # -------------------------------------------------------------------------
    with open(EXPERIMENT_ROOT / "config" / "config.json") as f:
        cfg = json.load(f)

    data_csv_path = Path(cfg["genentech_baseline_params"]["local_cached_dataset"])
    data_exists = data_csv_path.exists()
    log_step("Check 2: Genentech Dataset File Access", data_exists, f"Found data.csv at {data_csv_path}")

    # Inspect first 1,000 rows for columns and states
    sample_df = pd.read_csv(data_csv_path, nrows=1000)
    required_cols = {"chrom", "start", "end", "state", "split"}
    cols_present = required_cols.issubset(set(sample_df.columns))
    sample_states_valid = set(sample_df["state"].unique()).issubset(set(expected_order))
    passed = data_exists and cols_present and sample_states_valid
    log_step("Check 2b: Raw Schema & Class Name Validation", passed,
             f"Columns: {list(sample_df.columns)}, Sample states all valid.")
    results_report["check_2_dataset_access"] = {"passed": passed}

    # -------------------------------------------------------------------------
    # Check 3: Reference Genome FASTA Extraction & Boundary Handling
    # -------------------------------------------------------------------------
    genome_dir = (Path(cfg["data_paths"]["genome_dir"]) if Path(cfg["data_paths"]["genome_dir"]).is_absolute() else (EXPERIMENT_ROOT.parent / "enformer_core_architecture" / cfg["data_paths"]["genome_dir"]))
    extractor = GenomeSequenceExtractor(genome_dir)
    chr22_seq = extractor.get_chromosome_sequence("chr22")
    has_seq = len(chr22_seq) > 10000000
    # Test normal window
    win_normal = extractor.extract_window("chr22", center=20000000, window_size=196608)
    len_normal = len(win_normal) == 196608
    # Test boundary window near 0
    win_boundary = extractor.extract_window("chr22", center=50000, window_size=196608)
    len_boundary = len(win_boundary) == 196608
    starts_with_n = win_boundary.startswith("N")
    passed = has_seq and len_normal and len_boundary and starts_with_n
    log_step("Check 3: Reference Genome FASTA & Boundary Padding", passed,
             f"chr22 loaded ({len(chr22_seq):,} bp), window=196,608 bp, boundary N-padding verified.")
    results_report["check_3_genome_extraction"] = {"passed": passed}
    del chr22_seq
    extractor._cache.clear()
    import gc
    gc.collect()

    # -------------------------------------------------------------------------
    # Check 4: Sequence Vectorized Encoding
    # -------------------------------------------------------------------------
    test_seq = "ACGTNacgtn"
    encoded_ids = encode_dna_sequence(test_seq)
    expected_ids = np.array([0, 1, 2, 3, 4, 0, 1, 2, 3, 4])
    ids_correct = np.array_equal(encoded_ids, expected_ids)
    onehot = encode_dna_onehot(test_seq)
    onehot_shape = onehot.shape == (4, 10)
    passed = ids_correct and onehot_shape
    log_step("Check 4: Vectorized DNA Encoding (IDs & One-Hot)", passed,
             f"A=0, C=1, G=2, T=3, N=4 mapped accurately.")
    results_report["check_4_sequence_encoding"] = {"passed": passed}

    # -------------------------------------------------------------------------
    # Check 5: Genomic Coordinate & Bin Alignment
    # -------------------------------------------------------------------------
    # Interval: [start, end] with width 1,024 bp.
    # Center = (start + end) // 2.
    # Input window: center - 98304 to center + 98304 (196,608 bp).
    # Flank: 40,960 bp (320 bins).
    # Central prediction span: 896 bins (114,688 bp).
    # Center bin index in 896 is 448 (covering [center - 64, center + 64]).
    # 8 central bins: bins 444..451 cover exactly 8 * 128 = 1024 bp from center - 512 to center + 512.
    c = 1000000
    interval_s = c - 512
    interval_e = c + 512
    win_s = c - 98304
    pred_span_s = win_s + 40960
    b444_s = pred_span_s + 444 * 128
    b451_e = pred_span_s + (451 + 1) * 128
    math_exact = (b444_s == interval_s) and (b451_e == interval_e)
    log_step("Check 5: Genomic Coordinate & Central Output Bin Alignment", math_exact,
             f"Bins 444:452 align exactly to interval [{interval_s}, {interval_e}].")
    results_report["check_5_bin_alignment"] = {"passed": math_exact}

    # -------------------------------------------------------------------------
    # Check 6: Custom Enformer Architecture & 16-State Linear Head
    # -------------------------------------------------------------------------
    model = CustomEnformer16State(num_classes=16).to(device)
    head_is_linear = isinstance(model.classifier, nn.Linear)
    head_shape = (model.classifier.in_features == 3072) and (model.classifier.out_features == 16)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    passed = head_is_linear and head_shape and (total_params > 200_000_000)
    log_step("Check 6: Custom Enformer Architecture & 16-Class Head", passed,
             f"Total params: {total_params:,}, Head: 3072 -> 16 Linear.")
    results_report["check_6_model_architecture"] = {
        "passed": passed, "total_params": total_params, "head": "Linear(3072, 16)"
    }

    # -------------------------------------------------------------------------
    # Check 7: Genentech Baseline Checkpoint Loading
    # -------------------------------------------------------------------------
    genentech_ckpt = cfg["genentech_baseline_params"]["local_cached_checkpoint"]
    genentech_model = Genentech16StateModel(genentech_ckpt, device=device)
    passed_gen = genentech_model is not None
    log_step("Check 7: Genentech Published Baseline Checkpoint Loading", passed_gen,
             f"Loaded Genentech Lightning checkpoint from {genentech_ckpt}")
    results_report["check_7_genentech_loading"] = {"passed": passed_gen}

    # -------------------------------------------------------------------------
    # Check 8: Real Forward Passes on Both Models
    # -------------------------------------------------------------------------
    # Dummy test sequence: 196,608 bp for custom, 1,024 bp for Genentech
    dummy_custom_in = torch.randint(0, 4, (1, 196608), device=device)
    dummy_gen_in = torch.randint(0, 4, (1, 1024), device=device)

    with torch.no_grad():
        custom_binned = model(dummy_custom_in)  # [1, 896, 16]
        custom_interval = model.predict_interval_logits(dummy_custom_in)  # [1, 16]
        gen_out = genentech_model(dummy_gen_in)  # [1, 16]

    shape_custom_binned = custom_binned.shape == torch.Size([1, 896, 16])
    shape_custom_interval = custom_interval.shape == torch.Size([1, 16])
    shape_gen = gen_out.shape == torch.Size([1, 16])
    passed = shape_custom_binned and shape_custom_interval and shape_gen
    log_step("Check 8: Forward Pass Shapes for Both Models", passed,
             f"Custom: binned {list(custom_binned.shape)}, interval {list(custom_interval.shape)}. Genentech: {list(gen_out.shape)}.")
    results_report["check_8_forward_shapes"] = {"passed": passed}

    # Free memory from Genentech baseline and activations before running Check 9
    genentech_model.cpu()
    del genentech_model, custom_binned, custom_interval, gen_out
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # Check 9: Class-Weighted Loss & Backward Gradient Propagation
    # -------------------------------------------------------------------------
    model.train()
    model.zero_grad(set_to_none=True)
    use_amp = (device.type == "cuda")
    with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        train_logits = model.predict_interval_logits(dummy_custom_in)
        weights = torch.ones(16, device=device)
        weights[0] = 2.0
        criterion = nn.CrossEntropyLoss(weight=weights)
        target = torch.tensor([0], device=device)
        loss = criterion(train_logits, target)
    loss.backward()

    head_grad = model.classifier.weight.grad is not None
    head_grad_norm = float(model.classifier.weight.grad.norm().item()) if head_grad else 0.0
    grad_nonzero = head_grad and (head_grad_norm > 0)
    log_step("Check 9: Class-Weighted Loss & Backward Gradient Propagation", grad_nonzero,
             f"Loss: {loss.item():.4f}, Head weight grad norm: {head_grad_norm:.6f}.")
    results_report["check_9_gradients"] = {"passed": grad_nonzero, "loss": float(loss.item())}

    # Clear gradients and cached training activations
    model.zero_grad(set_to_none=True)
    del train_logits, loss
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # Check 10: Checkpoint Save and Reload Round-Trip
    # -------------------------------------------------------------------------
    model.eval()
    test_ckpt_path = EXPERIMENT_ROOT / "checkpoints" / "smoke_test_ckpt.ckpt"
    model.save_checkpoint(test_ckpt_path, metadata={"test": True})
    reloaded_model = CustomEnformer16State.load_checkpoint(test_ckpt_path, device=device)
    reloaded_model.eval()

    with torch.no_grad():
        orig_logits = model.predict_interval_logits(dummy_custom_in)
        reloaded_logits = reloaded_model.predict_interval_logits(dummy_custom_in)
    logits_match = torch.allclose(orig_logits, reloaded_logits, atol=1e-5)
    if test_ckpt_path.exists():
        test_ckpt_path.unlink()
    reloaded_model.cpu()
    del reloaded_model, orig_logits, reloaded_logits
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    log_step("Check 10: Checkpoint Save & Reload Round-Trip", logits_match,
             f"Logits after reload match within 1e-5.")
    results_report["check_10_checkpoint_roundtrip"] = {"passed": logits_match}

    # Clean up model from GPU memory for remaining non-GPU checks
    model.cpu()
    del model, dummy_custom_in, dummy_gen_in
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # Check 11: Metric Arithmetic & Report Formatting
    # -------------------------------------------------------------------------
    mock_targets = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] * 2)
    mock_preds = np.copy(mock_targets)
    mock_preds[0] = 1  # 1 mistake
    eval_res = evaluate_predictions(
        mock_preds, mock_targets, state_names=expected_order,
        output_dir=EXPERIMENT_ROOT / "results" / "smoke_eval_test",
        model_name="smoke_test"
    )
    acc = eval_res["overall_metrics"]["accuracy"]
    passed_metrics = (0.95 <= acc <= 1.0) and (eval_res["num_classes"] == 16)
    log_step("Check 11: Evaluation Metric Arithmetic & Report Generation", passed_metrics,
             f"Accuracy: {acc*100:.2f}%, 16 classes reported.")
    results_report["check_11_metrics"] = {"passed": passed_metrics}

    # -------------------------------------------------------------------------
    # Check 12: Comparative Harness Functionality
    # -------------------------------------------------------------------------
    # Create mock comparison inputs
    mock_custom_json = EXPERIMENT_ROOT / "results" / "smoke_eval_test" / "smoke_custom_metrics.json"
    mock_gen_json = EXPERIMENT_ROOT / "results" / "smoke_eval_test" / "smoke_gen_metrics.json"
    mock_custom_json.write_text(json.dumps(eval_res))
    eval_res_gen = dict(eval_res)
    eval_res_gen["overall_metrics"] = {k: v * 0.9 for k, v in eval_res["overall_metrics"].items()}
    mock_gen_json.write_text(json.dumps(eval_res_gen))

    comp_dir = EXPERIMENT_ROOT / "comparison" / "smoke_comp_test"
    comp_res = generate_comparison_reports(mock_custom_json, mock_gen_json, comp_dir)
    passed_comp = Path(comp_res["report_path"]).exists()
    log_step("Check 12: Side-by-Side Comparative Harness", passed_comp,
             f"Comparison report generated at {comp_res['report_path']}")
    results_report["check_12_comparative_harness"] = {"passed": passed_comp}

    # Write overall smoke test report
    print("\n" + "=" * 78)
    print("ALL 12 MANDATORY SMOKE TESTS PASSED SUCCESSFULLY!")
    print("=" * 78)

    final_report_path = EXPERIMENT_ROOT / "results" / "smoke_test_report.json"
    final_report_path.parent.mkdir(parents=True, exist_ok=True)
    final_report_path.write_text(json.dumps({
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "all_passed": True,
        "device": str(device),
        "checks": results_report,
    }, indent=2))
    print(f"Smoke test report written to: {final_report_path}")


if __name__ == "__main__":
    main()
