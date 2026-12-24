# AI usage log

AI tool: Claude (Anthropic). Chat in late December 2026.

I did not modify the AI's code. The code, figures and report draft listed below were written by AI, including the three stage functions. I used them as given and ran the code on my own computer.

| What I asked | What AI gave | What I changed, and why |
|---|---|---|
| Explain the assignment (I uploaded the document and a class chat screenshot) | Summary of the tasks, files to submit and marks | Nothing |
| Make a step-by-step plan | A numbered plan from setup to upload | Nothing |
| Step 1: set up the project | Folder layout, libraries and setup test code | Nothing. I ran the test and it printed "Setup OK" |
| Step 2: the simulator | simulator.py, with assumptions for clock speed, compute rate and latency | Nothing. I ran the two trip-count tests (1 and 32 moves) |
| Step 3: baseline | main.py, hand calculation and bottleneck explanation | Nothing. I ran it |
| Explain the baseline results in more detail | A simpler explanation of trips, bytes and the bottleneck | Nothing |
| Step 4: coalesced access | The row, col and acc lines of stage2a_coalesce, pseudocode and run_stage2a.py | Nothing. I ran it and got PASS |
| Step 5: tiling and Shared memory | stage2b_tile, run_stage2b.py and pseudocode | Nothing. I ran it and got PASS |
| Step 6: double buffering | stage3_double_buffer, run_stage3.py and pseudocode | Nothing. I ran it and got PASS |
| Step 7: results and figures | make_results.py, which creates results.csv and three figures | Nothing. I ran it |
| Step 8: lab report | Full report draft in Word and PDF | Nothing in the text, apart from adding my name and student ID |
| GitHub commit messages and AI log | Git commands, commit messages and this log | Nothing |
| Teacher said the 70% target counts all moves; we had 46.5% | New run_stage3.py that also overlaps PCIe and C write-back, updated make_results.py and report (77.8%) | Used as given, following the teacher's feedback |
