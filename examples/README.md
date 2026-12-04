# Illustrative input examples

The CSV examples below are synthetic and are **not study observations**. They demonstrate the required schema only. A separate real-data example is described at the end.

- `example_auto.json`: splits one CSV by Country. ExampleA pools two provinces; ExampleB is one independent annual series with a different period.
- `example_independent_and_aggregate.json`: splits by Province, runs A1, A2, B1 independently and creates an additional pooled experiment ExampleA from A1+A2.

- `example_independent_no_area.json`: runs A1, A2, B1 independently without a harvested-area column. No aggregate is requested.

From the package root, run `python custom_study.py --spec examples/example_auto.json --stage check` to inspect the plan, or use `--stage prepare --workspace demo_auto` to create the normalized input snapshots. Use a new workspace folder for each application. These examples are format demonstrations, not tests of agronomic performance.

### Real-data example: Finland national potato yield

`input_data/FIN_Potato_national.xlsx` is a real-data example for independent analysis of national potato yield in Finland (1961–2022, 62 annual records, 24 climate predictors). It does not contain `Harvested_Area`, which is not required for this application. This example is separate from the WhF reproduction experiment (1999–2022). For new applications, use yield in t/ha and climate predictors in their original physical units. Data reuse is subject to the applicable source-data terms.

From the package root, check the example without fitting models:

```bash
python custom_study.py --spec examples/example_fin_potato_national.json --stage check
```

Run the independent example using P10/P90 and FULL_DATA in a new workspace:

```bash
python custom_study.py --spec examples/example_fin_potato_national.json --workspace FIN_Potato_Results --stage pipeline
```

Optionally run nested LOYO after the workspace exists (62 outer folds):

```bash
python custom_study.py --workspace FIN_Potato_Results --stage pipeline --mode NESTED_LOYO
```

Alternatively, run `python launch.py`, choose option 2, select `input_data/FIN_Potato_national.xlsx`, crop Potato, layout 2 (independent), no split column, subunit `NONE`, percentiles 10 and 90, evaluation 1 (FULL_DATA), confirm units after checking them, case code FIN, automatic predictors, no aggregate, and a new workspace. Choose prepare only or prepare and run at the final prompt. Select the single workbook, not the entire `input_data` folder. Constant predictors may be excluded by feature screening.
