# Workflow profiling reports

Each report records the hardware, software revisions and workload behind its measurements. Choose a report for your workflow and match its settings before comparing throughput.

| Workflow | Date | GPU | Workload | Reference data |
| --- | --- | --- | --- | --- |
| [`endoluminal_navigation`](endoluminal_navigation/2026-12-16-rtx-pro-6000/README.md) | 2026-12-16 | RTX PRO 6000 Blackwell | Headless demo, 1 to 512 environments, with and without 256 × 256 fluoroscopy | [Comparison ZIP](endoluminal_navigation/2026-12-16-rtx-pro-6000/comparison.zip) |

## Add a report

1. Create `docs/profiling/<workflow>/<YYYY-MM-DD>-<gpu>/` using the workflow ID from `./run.sh list`. Add a short workload suffix if two reports would share a folder.
2. Put the report in `README.md` beside its plots and summary CSVs. Record the capture command, input assets, versions, warmup, measured steps and how you calculated throughput.
3. Include the small exports needed to compare another run. Keep full traces, event databases and console logs outside Git. Check exports for local paths, environment variables and credentials before sharing.
4. Add a row here and link the report from the relevant workflow guide.
