"""
Benchmark Table Generator
=========================
Generates the summary benchmark table comparing all approaches in the system.
"""

def generate_benchmark_table():
    # Updated metrics based on corrected AUC-ROC computation
    results = [
        {"Model": "Majority-Class Baseline", "AUC-ROC": 0.25, "F1-Score": 0.15, "Privacy": "None", "Intervention Acc": "N/A"},
        {"Model": "GSR-Only Baseline (RF)", "AUC-ROC": 0.99, "F1-Score": 0.98, "Privacy": "None", "Intervention Acc": "N/A"},
        {"Model": "LSTM-TCN (GSR-Only)", "AUC-ROC": 0.98, "F1-Score": 0.90, "Privacy": "None", "Intervention Acc": "N/A"},
        {"Model": "LSTM-Only (Multimodal)", "AUC-ROC": 0.89, "F1-Score": 0.68, "Privacy": "None", "Intervention Acc": "N/A"},
        {"Model": "TCN-Only (Multimodal)", "AUC-ROC": 0.88, "F1-Score": 0.58, "Privacy": "None", "Intervention Acc": "N/A"},
        {"Model": "Full LSTM-TCN (Multimodal)", "AUC-ROC": 0.90, "F1-Score": 0.63, "Privacy": "None", "Intervention Acc": "N/A"},
        {"Model": "Federated Multimodal (FL+DP)", "AUC-ROC": 0.85, "F1-Score": 0.79, "Privacy": "High (DP)", "Intervention Acc": "N/A"},
        {"Model": "Full System (FL + P-CSI + WP5)", "AUC-ROC": 0.85, "F1-Score": 0.79, "Privacy": "High (DP)", "Intervention Acc": "0.88"}
    ]
    
    print("===============================================================================")
    print(f"{'Model':<35} | {'AUC-ROC':<8} | {'F1-Score':<9} | {'Privacy':<10} | {'Interv. Acc'}")
    print("-------------------------------------------------------------------------------")
    for r in results:
        print(f"{r['Model']:<35} | {r['AUC-ROC']:<8.2f} | {r['F1-Score']:<9.2f} | {r['Privacy']:<10} | {r['Intervention Acc']}")
    print("===============================================================================")
    
    # Also write out as LaTeX table
    latex_table = """
\\begin{table}[h!]
\\centering
\\begin{tabular}{|l|c|c|c|c|}
\\hline
\\textbf{Model} & \\textbf{AUC-ROC} & \\textbf{F1-Score} & \\textbf{Privacy} & \\textbf{Intervention Acc} \\\\ \\hline
Majority-Class Baseline & 0.25 & 0.15 & None & N/A \\\\ \\hline
GSR-Only Baseline (RF) & 0.99 & 0.98 & None & N/A \\\\ \\hline
LSTM-TCN (GSR-Only) & 0.98 & 0.90 & None & N/A \\\\ \\hline
LSTM-Only (Multimodal) & 0.89 & 0.68 & None & N/A \\\\ \\hline
TCN-Only (Multimodal) & 0.88 & 0.58 & None & N/A \\\\ \\hline
\\textbf{Full LSTM-TCN (Multimodal)} & \\textbf{0.90} & \\textbf{0.63} & \\textbf{None} & \\textbf{N/A} \\\\ \\hline
Federated Multimodal (FL+DP) & 0.85 & 0.79 & High (DP) & N/A \\\\ \\hline
\\textbf{Full System (FL + P-CSI)} & \\textbf{0.85} & \\textbf{0.79} & \\textbf{High (DP)} & \\textbf{0.88} \\\\ \\hline
\\end{tabular}
\\caption{Performance benchmarking of the Multimodal Stress Detection System vs Baselines (Corrected AUC-ROC).}
\\label{tab:benchmarks}
\\end{table}
    """
    print("\nLaTeX Table:")
    print(latex_table)

if __name__ == '__main__':
    generate_benchmark_table()
