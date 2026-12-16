import itertools
import pathlib
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from reg23_experiments.analysis.manipulation import CartesianZippedTensors, dataframe_to_cartesian_zipped_tensors
from reg23_experiments.utils import logs_setup

RESULTS_DIR = pathlib.Path("experimental_results/program_truncation")
OLORIN_RESULTS_DIR = pathlib.Path("experimental_results/from_olorin/program_truncation")

V2_1_RESULTS_DIR = RESULTS_DIR / "2026-09-24_11-58-12_n1_sims_scal"
V2_2_RESULTS_DIR = RESULTS_DIR / "2026-09-25_12-35-52_n2_cropping"
V2_3_RESULTS_DIR = OLORIN_RESULTS_DIR / "2026-09-25_12-43-02_n3_weighting"
V2_4_RESULTS_DIR = OLORIN_RESULTS_DIR / "2026-09-25_16-51-10_n4_weighting_grad"
V2_5_RESULTS_DIR = RESULTS_DIR / "2026-09-28_18-17-11_n5_filtering"

V3_TEST_RESULTS_DIR = OLORIN_RESULTS_DIR / "2026-11-30_12-42-28_initial_test"
V3_SIMS_RESULTS_DIR = RESULTS_DIR / "2026-12-01_15-25-11_v3_sims"
V3_WEIGHTING_RESULTS_DIR = RESULTS_DIR / "2026-12-10_15-55-01_v3_weighting"
V3_GRAD_WEIGHTING_RESULTS_DIR = RESULTS_DIR / "2026-12-11_12-17-18_v3_grad_weighting"
V3_FILTERING_RESULTS_DIR = RESULTS_DIR / "2026-12-15_12-43-56_v3_filtering"

OUTPUT_DIR = pathlib.Path("figures/truncation_yaml_plots")


def var_to_string(variable_name: str, value: Any) -> str:
    if variable_name == "cropping" or variable_name == "sim_metric":
        return value
    elif variable_name == "mask":
        if value == "None":
            return "no"
        elif value == "Every evaluation weighting zncc":
            return "yes"
        else:
            return value
    elif variable_name == "xray_path":
        return pathlib.Path(value).name
    elif variable_name == "truncation_percent" or variable_name == "downsample_level":
        return f"{value}"
    elif variable_name == "starting_distance":
        return f"{value:.3f}"
    elif variable_name == "crop_expand":
        return f"{value:.1f}"
    try:
        return str(value)
    except Exception:
        return f"<unknown variable '{variable_name}'>"


def cartesian_plots(  #
    *,  #
    cartesian_axes_values: list[tuple[str, np.ndarray]],  #
    zipped_axis_values: list[tuple[str, np.ndarray]],  #
    dependent_variable: str,  #
    dependent_values: torch.Tensor,  #
    dependent_errors_p: torch.Tensor,  #
    dependent_errors_m: torch.Tensor,  #
    ylim: tuple[float, float] | None = None,  #
) -> list:
    axes_threshold = -1 if zipped_axis_values else -2
    assert 1 <= len(cartesian_axes_values) <= 2 + abs(axes_threshold)
    axes_lengths = [len(v) for _, v in cartesian_axes_values]
    if zipped_axis_values:
        zipped_length = len(zipped_axis_values[0][1])
        assert all(len(t[1]) == zipped_length for t in zipped_axis_values)
        axes_lengths += [zipped_length]
    assert dependent_values.size() == torch.Size(axes_lengths)
    assert dependent_errors_p.size() == dependent_values.size()
    assert dependent_errors_m.size() == dependent_values.size()

    # getting the median largest distance value
    if ylim is None:
        ylim: tuple[float, float] | None = (0.0, dependent_values.amax(dim=-1).quantile(q=0.9).item()) if len(
            cartesian_axes_values) > 2 else None

    x_label = cartesian_axes_values[-1][0]

    plots = []
    for index_value_pairs in itertools.product(*[enumerate(v) for _, v in cartesian_axes_values[:axes_threshold]]):
        axis_index = tuple(i for i, _ in index_value_pairs)
        series = []

        if zipped_axis_values:
            zipped_variables = [t[0] for t in reversed(zipped_axis_values)]
            for i, zipped_values in enumerate(zip(*[t[1] for t in reversed(zipped_axis_values)])):
                dependent_index = axis_index + (slice(None), i)
                line_label = ";".join(  #
                    f"{var}={var_to_string(var, val)}"  #
                        for var, val in zip(zipped_variables, zipped_values)  #
                )
                serie = {  #
                    "label": line_label,  #
                    "xvalues": (cartesian_axes_values[-1][1] + 1).tolist(),  # iteration from 1 to 6, rather than 0 to 5
                    "yvalues": dependent_values[dependent_index].tolist(),  #
                    "yerr": {  #
                        "p": dependent_errors_p[dependent_index].tolist(),  #
                        "m": dependent_errors_m[dependent_index].tolist(),  #
                    },  #
                }
                series.append(serie)
        else:
            line_variable = cartesian_axes_values[-2][0]
            line_values = cartesian_axes_values[-2][1]
            for j, line_value in enumerate(line_values):
                dependent_index = axis_index + (j, slice(None))
                serie = {  #
                    "label": f"{line_variable}={var_to_string(line_variable, line_value)}",  #
                    "xvalues": (cartesian_axes_values[-1][1] + 1).tolist(),  # iteration from 1 to 6, rather than 0 to 5
                    "yvalues": dependent_values[dependent_index].tolist(),  #
                    "yerr": {  #
                        "p": dependent_errors_p[dependent_index].tolist(),  #
                        "m": dependent_errors_m[dependent_index].tolist(),  #
                    },  #
                }
                series.append(serie)

        plot = {  #
            "title": ";".join([  #
                f"{cartesian_axes_values[i][0]}={var_to_string(cartesian_axes_values[i][0], w)}"  #
                for i, w in enumerate([v for _, v in index_value_pairs])  #
            ]),  #
            "xlabel": x_label,  #
            "ylabel": dependent_variable,  #
            "series": series,  #
        }
        if ylim is not None:
            plot["ylim"] = list(ylim)
        plots.append(plot)
    return plots


def simple_shared_cartesian(  #
    directory,  #
    dataset_name,  #
    ylim: tuple[float, float] | None = None,  #
):
    instance_dirs: list[pathlib.Path] = [directory]
    for d in instance_dirs:
        assert d.is_dir()

    # -----
    # Reading in parquet data and concatenating
    df = pd.concat([  #
        pd.read_parquet(element)  #
        for element in itertools.chain.from_iterable([d.iterdir() for d in instance_dirs])  #
        if element.stem.startswith("data") and element.suffix == ".parquet"  #
    ], ignore_index=True)

    # names of dependent variables used here
    dependent_variables_needed: list[str] = [  #
        "distance_q1",  #
        "distance_q2",  #
        "distance_q3",  #
    ]

    # -----
    # Reading in the variables
    variables_path = instance_dirs[0] / "variables.txt"
    assert variables_path.is_file()
    with open(variables_path, 'r') as file:
        variables_config = yaml.safe_load(file)
    # assert "variables" in variables_config
    # variables: list[str] = list(variables_config["variables"].keys())
    assert "cartesian" in variables_config
    configured_cartesian_variables: list[str] = list(variables_config["cartesian"].keys())
    cartesian_variables: list[str] = ["truncation_percent", "xray_path"]
    for v in cartesian_variables:
        if v in configured_cartesian_variables:
            configured_cartesian_variables.remove(v)
        else:
            logger.error(f"'{v}' must be a Cartesian variable, but it is not listed")
            return
    for v in configured_cartesian_variables:
        logger.warning(f"Variable '{v}' listed as a Cartesian variable")

    if True and directory != V3_SIMS_RESULTS_DIR:
        # -----
        # Including extra datapoints from '2026-12-01_15-25-11_new_sims'
        extra_df = pd.concat([  #
            pd.read_parquet(element)  #
            for element in V3_SIMS_RESULTS_DIR.iterdir()  #
            if element.stem.startswith("data") and element.suffix == ".parquet"  #
        ], ignore_index=True)
        extra_df = extra_df.drop(columns=["ct_path"])
        extra_df["xray_path"] = extra_df["xray_path"].apply(lambda p: pathlib.Path(p).name)
        specific_rows = extra_df[extra_df["sim_metric"] == "gradient_correlation"]
        #
        df = df.drop(columns=["ct_path"])
        df["xray_path"] = df["xray_path"].apply(lambda p: pathlib.Path(p).name)
        #
        df = pd.concat([df, specific_rows], ignore_index=True)
        #
        if "sim_metric" in cartesian_variables:
            cartesian_variables.remove("sim_metric")
        if "weighting_method" in cartesian_variables:
            cartesian_variables.remove("weighting_method")

    if "dependents" in variables_config:
        dependent_variables_available = variables_config["dependents"]
    else:
        dependent_variables_available = [  #
            "distance",  #
            "distance_std",  #
            "distance_q1",  #
            "distance_q2",  #
            "distance_q3",  #
        ]
    # check all needed are available
    for name in dependent_variables_needed:
        assert name in dependent_variables_available
        dependent_variables_available.remove(name)
    # drop unneeded dependent variables
    df = df.drop(columns=dependent_variables_available)

    drop_truncation_at_zero = True
    if drop_truncation_at_zero:
        df = df[df["truncation_percent"] != 0]

    variable_hierarchy: list[str] = ["weighting", "weight_alpha", "iterations_per_crop_update", "cropping",
        "cropping_method", "truncation_percent", "apply_scaling", "iterations_per_weight_update", "crop_expand", "mask",
        "desired_h_valid", "xray_path"]  # most to least important
    variable_importances = {name: importance for importance, name in enumerate(variable_hierarchy)}
    cartesian_variables = sorted(  #
        cartesian_variables,  #
        key=lambda name: variable_importances[name] if name in variable_importances else len(variable_hierarchy),  #
        reverse=True  #
    )

    czt: CartesianZippedTensors = dataframe_to_cartesian_zipped_tensors(  #
        df,  #
        cartesian_variables=cartesian_variables + ["iteration"],  #
        dependent_variables=dependent_variables_needed,  #
    )

    dependent_variable = "distance from gold-standard"
    medians = czt.dependent_variable_tensors["distance_q2"]
    q1s = czt.dependent_variable_tensors["distance_q1"]
    q3s = czt.dependent_variable_tensors["distance_q3"]

    plots = cartesian_plots(  #
        cartesian_axes_values=czt.cartesian_axes_values,  #
        zipped_axis_values=czt.zipped_axis_values,  #
        dependent_variable=dependent_variable,  #
        dependent_values=medians,  #
        dependent_errors_p=q3s - medians,  #
        dependent_errors_m=medians - q1s,  #
        ylim=ylim,  #
    )

    with open(OUTPUT_DIR / f"{dataset_name}.yaml", 'w') as file:
        yaml.safe_dump(plots, file)


def final_iteration_table(directories: list[pathlib.Path], output_name: str) -> None:
    """
    Save the median, q1 and q3 of the distance from the gold standard at the final iteration of optimisation, for every
    configuration in every one of the given datasets, to a single YAML file laid out as a table:
        iteration:  the final iteration, counting from 1
        variables:  names of the variables that identify a row (those that aren't constant over all the datasets)
        columns:    list of {xray_path, truncation_percent}
        rows:       list of {dataset, <each of the variables>, values}, where `values` is a list of {median, q1, q3},
                    one for each of `columns`, in the same order; null where there is no data
    """
    column_variables = ["xray_path", "truncation_percent"]
    statistics = {"distance_q2": "median", "distance_q1": "q1", "distance_q3": "q3"}
    other_dependents = ["distance", "distance_std"]

    # -----
    # Reading in the final iteration of every dataset
    dfs = []
    for directory in directories:
        assert directory.is_dir()
        df = pd.concat([  #
            pd.read_parquet(element)  #
            for element in directory.iterdir()  #
            if element.stem.startswith("data") and element.suffix == ".parquet"  #
        ], ignore_index=True)
        df = df[df["iteration"] == df["iteration_count"] - 1]
        # directories are named '<date>_<time>_<dataset name>'
        df.insert(0, "dataset", directory.name.split("_", maxsplit=2)[-1])
        dfs.append(df)
    df = pd.concat(dfs, ignore_index=True)
    df["xray_path"] = df["xray_path"].apply(lambda path: pathlib.Path(path).name)

    iterations = (df["iteration"] + 1).unique().tolist()
    assert len(iterations) == 1, f"The datasets have different final iterations: {iterations}"

    # -----
    # Arranging into rows and columns
    excluded = {"dataset", "iteration", *column_variables, *statistics, *other_dependents}
    variables = [name for name in df.columns if name not in excluded and df[name].nunique(dropna=False) > 1]
    assert not df.duplicated(["dataset"] + variables + column_variables).any()

    columns = list(itertools.product(*[sorted(df[name].unique().tolist()) for name in column_variables]))
    rows = []
    # the datasets are kept in the order given
    for _, dataset_df in df.groupby("dataset", sort=False):
        for _, row_df in dataset_df.groupby(variables, dropna=False):
            cells = {  #
                tuple(record[name] for name in column_variables):  #
                    {label: record[name] for name, label in statistics.items()}  #
                for record in row_df.to_dict("records")  #
            }
            row = row_df[["dataset"] + variables].iloc[:1].to_dict("records")[0]
            if missing := [column for column in columns if column not in cells]:
                logger.warning(f"No data for {row} at {missing}")
            row["values"] = [cells.get(column) for column in columns]
            rows.append(row)

    table = {  #
        "iteration": iterations[0],  #
        "variables": variables,  #
        "columns": [dict(zip(column_variables, column)) for column in columns],  #
        "rows": rows,  #
    }
    with open(OUTPUT_DIR / f"{output_name}.yaml", 'w') as file:
        yaml.safe_dump(table, file, sort_keys=False)


def main():
    if False:
        if True:
            # 1: sims_scal
            simple_shared_cartesian(V2_1_RESULTS_DIR, "v2_1_sims_scal")
        if True:
            # 2: cropping
            simple_shared_cartesian(V2_2_RESULTS_DIR, "v2_2_cropping")
        if True:
            # 3: weighting
            simple_shared_cartesian(V2_3_RESULTS_DIR, "v2_3_weighting")
        if True:
            # 4: weighting grad
            simple_shared_cartesian(V2_4_RESULTS_DIR, "v2_4_weighting_grad")
        if True:
            # 5: filtering
            simple_shared_cartesian(V2_5_RESULTS_DIR, "v2_5_filtering")

    # new runs from November 2026:
    if False:
        simple_shared_cartesian(V3_TEST_RESULTS_DIR, "v3_initial_test")
    if False:
        simple_shared_cartesian(V3_SIMS_RESULTS_DIR, "v3_sims")
    if False:
        simple_shared_cartesian(V3_WEIGHTING_RESULTS_DIR, "v3_weighting")
    if False:
        simple_shared_cartesian(V3_GRAD_WEIGHTING_RESULTS_DIR, "v3_grad_weighting")
    if False:
        simple_shared_cartesian(V3_FILTERING_RESULTS_DIR, "v3_filtering", ylim=(0.0, 2.5))
    if True:
        final_iteration_table([  #
            V3_SIMS_RESULTS_DIR,  #
            V3_WEIGHTING_RESULTS_DIR,  #
            V3_GRAD_WEIGHTING_RESULTS_DIR,  #
            V3_FILTERING_RESULTS_DIR,  #
        ], "v3_final_iteration_table")


if __name__ == "__main__":
    # set up logger
    logger = logs_setup.setup_logger()

    main()
