Fixes a crash in the Qwen4 engine: a prompt read could stop with "an illegal memory access" on some card layouts (seen with uneven layer splits such as on mixed cards, and possible on one card).

**Qwen4-35B-A3B**
- **No crash reading a prompt on an uneven layout:** llama.cpp's MMQ expert kernel reads one tile (up to 128 entries) of
  the row table past an expert's rows before it checks the count; the engine sized those tables exactly, so when one
  expert received a whole prompt chunk and the table ended at a page boundary, the read faulted (seen on 4 T4s with
  `--split-layers 10,12,11,7` and a 1024-token chunk; the layout and card mix decide where the table lands). The tables
  now carry 4096 spare zero entries (32 KB a card; the answers are unchanged). `SAGUARO_Q36_MMQ_PAD=0` gives the old sizes.
- `SAGUARO_Q36_MTP_TRACE=3` names each MMQ step of a prompt read (for diagnosis).

Based on Project Maya v1.1.90 (as 1.2.11).
