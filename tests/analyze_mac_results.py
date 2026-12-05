"""
Analyze MAC Distribution Experiment Results

Reads results from sim_build/results_mac_*.json and generates a comparison table.

Usage:
    python tests/analyze_mac_results.py

Output:
    - Console table with comparison
    - sim_build/mac_comparison_report.txt

Author: [Thesis Project]
Date: 2025-01-18
"""

import json
from pathlib import Path
from datetime import datetime


def load_results():
    """Load all experiment results."""
    project_root = Path(__file__).parent.parent
    sim_build = project_root / "sim_build"

    results = []
    for mac_count in [1, 2, 4, 8]:
        results_file = sim_build / f"results_mac_{mac_count}.json"
        if results_file.exists():
            with open(results_file) as f:
                data = json.load(f)
                results.append(data)
        else:
            results.append({
                "num_macs": mac_count,
                "error": "No results file"
            })

    return results


def generate_report(results):
    """Generate comparison report."""

    lines = []
    lines.append("="*80)
    lines.append("MAC DISTRIBUTION EXPERIMENT REPORT")
    lines.append("="*80)
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")
    lines.append("Architecture: Conv1D(1→8, k=5) → ReLU → Linear(8→1)")
    lines.append("Dataset: ECG5000 (500 train, 4500 test)")
    lines.append("Input: 64 samples, binary classification")
    lines.append("")
    lines.append("="*80)
    lines.append("")

    # Table header
    lines.append(f"{'MACs':<6} {'Slots':<6} {'Resources':<12} {'Cycles/Iter':<14} {'Loss':<10} {'Accuracy':<10} {'Time(s)':<10}")
    lines.append("-"*80)

    valid_results = []

    for r in results:
        if "error" in r:
            lines.append(f"{r['num_macs']:<6} {'?':<6} {'?':<12} ERROR: {r.get('error', 'Unknown')}")
        else:
            macs = r['num_macs']
            slots = r.get('time_slots', '?')
            resource = f"{r.get('resource_pct', 0):.1f}%"
            cycles = r.get('avg_iteration_cycles', 0)
            loss = r.get('final_loss', 0)
            acc = r.get('final_accuracy', 0)
            elapsed = r.get('elapsed_s', 0)

            lines.append(f"{macs:<6} {slots:<6} {resource:<12} {cycles:<14.0f} {loss:<10.4f} {acc:<10.1f}% {elapsed:<10.1f}")
            valid_results.append(r)

    lines.append("-"*80)
    lines.append("")

    # Analysis
    if len(valid_results) >= 2:
        lines.append("ANALYSIS")
        lines.append("-"*40)

        # Sort by MAC count
        valid_results.sort(key=lambda x: x['num_macs'])

        min_macs_result = valid_results[0]
        max_macs_result = valid_results[-1]

        # Latency comparison
        min_cycles = min_macs_result['avg_iteration_cycles']
        max_cycles = max_macs_result['avg_iteration_cycles']

        lines.append("")
        lines.append("Latency Analysis:")
        lines.append(f"  - Fastest config: {max_macs_result['num_macs']} MACs ({max_cycles:.0f} cycles)")
        lines.append(f"  - Slowest config: {min_macs_result['num_macs']} MAC ({min_cycles:.0f} cycles)")
        lines.append(f"  - Speedup ({max_macs_result['num_macs']} vs {min_macs_result['num_macs']}): {min_cycles/max_cycles:.2f}x")

        # Resource comparison
        lines.append("")
        lines.append("Resource Analysis:")
        for r in valid_results:
            savings = 100 - r['resource_pct']
            lines.append(f"  - {r['num_macs']} MAC(s): {r['resource_pct']:.1f}% resources ({savings:.1f}% savings)")

        # Accuracy comparison
        lines.append("")
        lines.append("Accuracy Analysis:")
        accs = [(r['num_macs'], r['final_accuracy']) for r in valid_results]
        for macs, acc in accs:
            lines.append(f"  - {macs} MAC(s): {acc:.1f}%")

        avg_acc = sum(a for _, a in accs) / len(accs)
        lines.append(f"  - Average: {avg_acc:.1f}%")
        lines.append(f"  - Note: Accuracy should be similar across configs (same weights)")

        # Trade-off summary
        lines.append("")
        lines.append("="*40)
        lines.append("TRADE-OFF SUMMARY")
        lines.append("="*40)
        lines.append("")

        for r in valid_results:
            macs = r['num_macs']
            slots = r['time_slots']
            resource = r['resource_pct']
            cycles = r['avg_iteration_cycles']
            rel_latency = cycles / max_cycles

            lines.append(f"{macs} MAC(s):")
            lines.append(f"  Resources: {resource:.1f}% | Latency: {rel_latency:.2f}x | Time slots: {slots}")

            if macs == 1:
                lines.append("  → Best for: Minimum area, power-constrained devices")
            elif macs == 2:
                lines.append("  → Best for: Balanced area/latency trade-off")
            elif macs == 4:
                lines.append("  → Best for: Moderate latency requirements")
            else:
                lines.append("  → Best for: Maximum throughput, latency-critical applications")
            lines.append("")

    lines.append("="*80)

    return "\n".join(lines)


def main():
    project_root = Path(__file__).parent.parent

    print("Loading experiment results...")
    results = load_results()

    print("Generating report...")
    report = generate_report(results)

    # Print to console
    print("")
    print(report)

    # Save to file
    report_file = project_root / "sim_build" / "mac_comparison_report.txt"
    with open(report_file, 'w') as f:
        f.write(report)

    print(f"\nReport saved to: {report_file}")

    # Also save as JSON for further analysis
    json_file = project_root / "sim_build" / "mac_comparison_results.json"
    with open(json_file, 'w') as f:
        json.dump({
            "timestamp": datetime.now().isoformat(),
            "experiments": results,
        }, f, indent=2)

    print(f"JSON data saved to: {json_file}")


if __name__ == "__main__":
    main()
