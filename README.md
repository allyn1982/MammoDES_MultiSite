## NOTE: This manuscript is currently under review. A detailed README will be provided upon publication. 
## Getting Started

### 1. Installation

Clone or extract the repository and run the commands below from that folder. The site-specific simulation inputs are in `data/`.

```bash
python -m pip install -r requirement.txt
```

### 2. Run the baseline and AI-enabled workflows

These commands run Site 1 with historical no-show probabilities by site, hour, and exam type. The AI-enabled workflow uses standard staffing, 100% same-day acceptance, and no refill of freed diagnostic slots.

```bash
python run_simulation.py --site Site_1 --workflow baseline --no-show-model historical
python run_simulation.py --site Site_1 --workflow 1ss --no-show-model historical
```

Repeat with `Site_2` through `Site_5` to simulate the other sites. The daily logs for this configuration are saved under `output/historical_no_show/Site_1/matched_schedule/` in `output_temp_baseline/` and `output_temp_1ss/`.

For a sensitivity analysis, rerun the AI-enabled workflow with the desired option. For example, the following command sets same-day acceptance to 80%.

```bash
python run_simulation.py --site Site_1 --workflow 1ss --no-show-model historical --accept-rate 0.8
```

### 3. Analyze the simulation results

Use the same site, no-show model, and sensitivity options when selecting the saved results. These examples compare total RVUs within 10 operating hours and when all checked-in patients are allowed to finish.

```bash
python post_simulation_analysis.py --site Site_1 --task rvu --no-show-model historical --end-hour 10
python post_simulation_analysis.py --site Site_1 --task rvu --no-show-model historical --end-hour 100
```

To report exam volume by type across all five sites, first generate both workflows for each site, then run the following command. The Excel workbook is saved in `output/Results/`.

```bash
python post_simulation_analysis.py --site all --task exam-volume-by-type --no-show-model historical --end-hour 100
```

#### Sensitivity analysis with doubled service-time variability

Use `--service-sd-multiplier 2` to double each service-time standard deviation while keeping the input means fixed. Run both workflows at this setting for all five sites:

```bash
for site in Site_1 Site_2 Site_3 Site_4 Site_5; do
  python run_simulation.py --site "$site" --workflow baseline --no-show-model historical --service-sd-multiplier 2
  python run_simulation.py --site "$site" --workflow 1ss --no-show-model historical --service-sd-multiplier 2
done
```

Logs are saved under each site's `matched_schedule/service_sd_x2/` folder. Compare waiting times by site for the 10-hour and serve-all scenarios:

```bash
python post_simulation_analysis.py --site all --task waiting-time --no-show-model historical --service-sd-multiplier 2 --end-hour 10
python post_simulation_analysis.py --site all --task waiting-time --no-show-model historical --service-sd-multiplier 2 --end-hour 100
```

Omit the multiplier to analyze the standard-variability runs.

### 4. Command-line options

Run either script with `--help` to list its options.

```bash
python run_simulation.py --help
python post_simulation_analysis.py --help
```

| Shared option | Purpose |
| --- | --- |
| `--site Site_1` through `--site Site_5` | Select a site. Defaults to `Site_1`. |
| `--no-show-model {flat,historical}` | Select the no-show model. Defaults to `flat`. Historical mode uses rates by site, hour, and exam type. |
| `--no-show-rate RATE` | Set or select the flat no-show rate. Defaults to `0.10`. |
| `--accept-rate RATE` | Set or select the 1SS same-day diagnostic acceptance rate. Defaults to `1.0`. |
| `--ai-recall-sensitivity RATE` | Set or select the probability that AI flags a modeled screening recall. Defaults to `1.0`. |
| `--ai-positive-rate RATE` and `--radiologist-agreement-rate RATE` | Supply both for the two-rate AI sensitivity analysis. Their product sets the 1SS recall rate. |
| `--service-sd-multiplier {1,2}` | Use standard SDs (1, default) or doubled SDs (2). In post-simulation analysis, 2 is available only for `waiting-time`. |
| `--diagnostic-refill-rate RATE` | Set or select the probability of refilling a freed diagnostic slot with the same exam type. Defaults to `0.0`. |
| `--add-radiologist [COUNT]`, `--add-mammo [COUNT]`, `--add-us [COUNT]` | Add one resource type. Omitting the count adds one. Analysis compares the selected 1SS staffing scenario with the standard baseline. |
| `--scenario {standard,add-radiologist,add-mammo,add-us}` | Select standard staffing or a one-resource addition. Use separately from the resource-count flags. |

**Simulation only**

- `--workflow {baseline,1ss}` selects the workflow and is required.

**Post-simulation analysis only**

- `--task TASK` selects the analysis and defaults to `rvu`.
- `--end-hour HOURS` sets the exclusive exit cutoff in hours since 7 a.m. It defaults to `10`. Use `100` for the serve-all analysis.
- `--warm-up-days DAYS` sets how many initial simulation days to exclude. It defaults to `29`, so analysis begins on day 30.

| Analysis tasks | Options |
| --- | --- |
| RVUs and warm-up | `rvu`, `rvu-by-type`, `rvu-warmup` |
| Exam and patient volume | `exam-volume`, `exam-volume-by-type`, `patient-volume`, `baseline-patient-volume-cv`, `simulated-visits` |
| Clinic and patient time | `waiting-time`, `length-of-stay`, `operating-hours` |
| Screening and follow-up | `ai-false-positives`, `second-visits-avoided`, `days-saved`, `screening-recalls` |

Use `--site all` with `rvu-by-type`, `rvu-warmup`, `exam-volume-by-type`, `baseline-patient-volume-cv`, `simulated-visits`, `screening-recalls`, `second-visits-avoided`, `waiting-time`, or `days-saved`.
