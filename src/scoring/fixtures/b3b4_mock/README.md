Mock B3 / B4 output (race 1-20261107-04, ticker, oracle stream, mock backend; no model calls) used by
src/scoring/test_metrics_v1.py for the B4 gate mapping. Produced by:
`commentary/run.py run RUN_DIR --race 1-20261107-04 --oracle-stream --jobs sys:writer_ungated:ticker,sys:verifier_gated:ticker --mock --backend openrouter --model openai/gpt-6.1-terra --provider-only openai --price-in 2.5 --price-out 10`
(line files and calls/ only).
