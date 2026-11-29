# Improving Access in Breast Imaging Through AI-Enabled Same-Day Workflow Redesign

### Note: This paper is currently under review. A detailed README file will be provided upon publication. 

## Getting Started

### 1. Installation

Clone or extract the repository into a folder named `Cost_benefit_paper_github`. Run the commands below from that folder. The site-specific simulation inputs are in `data/`.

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

Run either script with `--help` to see the available options.
