# Copyright 2024 - Andrew Kwok Fai LUI,
# Robotics and Autonomous Systems Group, REF, RI
# and the Queensland University of Technology

__license__ = 'GPL'
__version__ = '1.0'
__status__ = 'Development'

""" The results export of a tile: an Excel workbook (and OSCAR CSV) of all DONE samples of the tile, with the
coral count trend chart, heatmaps and scatter plot as PNG files.

Used by the Bulk Export page (as a ZIP download) and, after each sample is processed, written unzipped into
the output folder of the processed tile sample (see export_results_to_sample_folder).
"""

import io, os, shutil, tempfile, threading
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import plotly.express as px
from cgras_datatools.logging_tools import logger
from detector.model import DETECT_DAO, CONFIG, SystemConfigNames, ClassHierarchyPresentation
from detector.dao_detect import SampleStatusNames
from detector.models.visualize import CoralObjectMapModel, CoralObjectMapModelHelper
from detector.models.heatmap_tools import HeatmapHelper

# the subfolder of a processed tile sample's output folder that holds the results export
RESULTS_SUBFOLDER = 'results'


def _build_oscar_csv(merged):
    from detector.web.blocks.oscar_csv import build_oscar_csv   # lazy: avoids importing the web blocks at module load
    return build_oscar_csv(merged)


def generate_tile_export_files(tile_id: str):
    """ Yield (filename, bytes) of the results export of a tile, the same files as in the Bulk Export ZIP """
    try:
        excel_bytes, csv_str = generate_excel_for_tile(tile_id)
        yield (f'{tile_id}_data.xlsx', excel_bytes)
        if csv_str is not None:
            yield (f'{tile_id}_data.csv', csv_str.encode() if isinstance(csv_str, str) else csv_str)
    except Exception:
        logger.exception(f'TileResultsExport: failed Excel for {tile_id}')
    for filename, img_bytes in generate_figures_for_tile(tile_id):
        yield (filename, img_bytes)


def export_results_to_sample_folder(tile_sample_id: str) -> str:
    """ Write the results export of the tile of a processed tile sample, unzipped, into
    <output folder of the sample>/results/; returns that folder, or None on failure. Never raises. """
    try:
        from detector.task_detection import DetectionTaskModel   # lazy: avoids a circular import
        tile_sample = DETECT_DAO.get_tile_sample(tile_sample_id)
        tile_id = tile_sample['tile_id'] if tile_sample else tile_sample_id.rsplit('_', 1)[0]
        sample_folder = DetectionTaskModel.get_cache_folder(tile_sample_id)
        if not sample_folder or not os.path.isdir(sample_folder):
            logger.warning(f'TileResultsExport: output folder of {tile_sample_id} not found ({sample_folder})')
            return None
        target = os.path.join(sample_folder, RESULTS_SUBFOLDER)
        # write into a temporary folder first, then swap, so that a failed export never leaves a partial folder
        staging = tempfile.mkdtemp(prefix='.results_', dir=sample_folder)
        count = 0
        try:
            for filename, content in generate_tile_export_files(tile_id):
                with open(os.path.join(staging, filename), 'wb') as f:
                    f.write(content)
                count += 1
            if count == 0:
                logger.warning(f'TileResultsExport: nothing to export for {tile_id} ({tile_sample_id})')
                return None
            if os.path.isdir(target):
                shutil.rmtree(target)
            os.rename(staging, target)
            staging = None
        finally:
            if staging and os.path.isdir(staging):
                shutil.rmtree(staging, ignore_errors=True)
        logger.info(f'TileResultsExport: {count} files of tile {tile_id} written to {target}')
        return target
    except Exception:
        logger.exception(f'TileResultsExport: export to the folder of {tile_sample_id} failed')
        return None


# exports run one at a time in a background thread, so that the processing of samples is not held up
_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix='TileResultsExport')


def export_results_to_sample_folder_async(tile_sample_id: str):
    return _EXECUTOR.submit(export_results_to_sample_folder, tile_sample_id)


def generate_figures_for_tile(tile_id: str):
    """Yield (filename, png_bytes) for trend chart, heatmaps and scatter plots."""
    coral_trend_model = DETECT_DAO.get_coral_count_trend_as_df(tile_id)
    if coral_trend_model is None or len(coral_trend_model) == 0:
        return

    coral_trend_model['batch_time'] = (
        pd.to_datetime(coral_trend_model['batch_time']).dt.date)
    coral_trend_model['batch_time'] = coral_trend_model.apply(
        lambda row: f'{row["batch_time"]} ({row["age"]} days)', axis=1)

    # --- Trend chart ---
    if len(coral_trend_model) > 1:
        trend_fig = px.line(coral_trend_model, x='age', y='coral_alive_count')
        trend_fig.update_traces(line=dict(color='rgb(255, 0, 0)', width=4))
        trend_fig.update_xaxes(
            title='Age (days since settlement)', visible=True,
            showticklabels=True, showgrid=True, gridwidth=1, gridcolor='LightGrey',
            range=[0, coral_trend_model.iloc[-1]['age']])
        trend_fig.update_yaxes(
            title='Coral count', visible=True,
            showticklabels=True, showgrid=True, gridwidth=1, gridcolor='LightGrey')
        trend_fig.update_layout(plot_bgcolor='rgb(255, 255, 225)')
        yield (f'{tile_id}_trend_chart.png', trend_fig.to_image(format='png'))

    # --- Heatmaps (all samples, alive-coral class) ---
    filter_class = CoralObjectMapModelHelper.VISCLASS_CORAL['value']
    color_scale = CONFIG.get(SystemConfigNames.HEATMAP_COLOUR_SCALE, None)
    default_count_range = HeatmapHelper.DEFAULT_COUNT_RANGE
    max_count = 0
    heatmap_figs = []
    latest_index = len(coral_trend_model) - 1
    for index in range(latest_index, -1, -1):
        sample = coral_trend_model.iloc[index]
        tile_sample_id = sample['tile_sample_id']
        title = f'Captured on {sample["batch_time"]}'
        if index == latest_index:
            title += ' (Latest)'
        try:
            vt_model = CoralObjectMapModel(tile_sample_id)
            count_map, count_label_map = vt_model.compute_object_count_map(
                filter_class, count_range=default_count_range)
            count_total = int(count_map.sum())
            fig = HeatmapHelper.generate_plotly_heatmap(
                count_map, count_label_map,
                title=f'{title} ({count_total})',
                fig_size=(640, 600), count_range=default_count_range,
                color_scale=color_scale)
            fig.update_layout(margin=dict(l=5, r=5, b=10, t=50, pad=0),
                              title=dict(font=dict(size=18, weight='bold'), yref='paper'))
            max_count = max(max_count, int(count_map.max()))
            heatmap_figs.append(fig)
        except Exception:
            logger.exception(f'TileResultsExport: heatmap failed for {tile_sample_id}')
    for fig in heatmap_figs:
        fig.update_layout(coloraxis=dict(cmax=max_count))
    for i, fig in enumerate(heatmap_figs):
        yield (f'{tile_id}_heatmap_{i}.png', fig.to_image(format='png'))

    # --- Scatter plot (latest sample) ---
    scatter_colour_map = {}
    for i, cat in enumerate(ClassHierarchyPresentation):
        scatter_colour_map[cat.name] = px.colors.qualitative.G10[i]
    latest_sample = coral_trend_model.iloc[latest_index]
    try:
        detected_df = DETECT_DAO.query_detected_objects(
            latest_sample['tile_sample_id'],
            present_classes=(
                ClassHierarchyPresentation.ALIVE_CORAL.value,
                ClassHierarchyPresentation.DEAD_CORAL.value,
                ClassHierarchyPresentation.OTHER.value))
        detected_df['present_class'] = detected_df['present_class'].apply(
            lambda c: ClassHierarchyPresentation(c).name)
        scatter_fig = px.scatter(
            detected_df, x='centre_x', y='centre_y',
            color='present_class', width=480, height=520,
            title=f'Objects on the tile on {latest_sample["batch_time"]} (Latest)',
            color_discrete_map=scatter_colour_map)
        scatter_fig.update_layout(
            margin=dict(l=5, r=5, t=60, b=5),
            plot_bgcolor='rgba(64, 64, 64, 1)',
            title=dict(font=dict(size=16, weight='bold')),
            legend=dict(orientation='h', yanchor='bottom', y=-0.20, xanchor='left', x=0.00))
        scatter_fig.update_xaxes(title='X Location', showgrid=False, range=[0, 1])
        scatter_fig.update_yaxes(title='Y Location', showgrid=False, range=[1, 0])
        yield (f'{tile_id}_scatterplot_0.png', scatter_fig.to_image(format='png'))
    except Exception:
        logger.exception(f'TileResultsExport: scatter plot failed for {tile_id}')

def generate_excel_for_tile(tile_id: str):
    """Generate (Excel bytes, OSCAR CSV str or None) for one tile_id — mirrors CountResultDownloadBlock logic."""
    with io.BytesIO() as output:
        writer = pd.ExcelWriter(output, engine='xlsxwriter')

        tile_info_df = DETECT_DAO.get_tile_info_from_tile_sample(tile_id, to_dataframe=True)
        tile_info_df.to_excel(writer, sheet_name='TileInfo', index=False)

        tile_sample_df = DETECT_DAO.list_tile_samples_of_tile_id(
            tile_id, status=SampleStatusNames.DONE.value)
        tile_sample_df.drop(
            columns=['spawn_time', 'status', 'priority', 'metadata'], inplace=True)
        tile_sample_df.to_excel(writer, sheet_name='TileSamples', index=False)

        coral_count_trend_df = DETECT_DAO.get_coral_count_trend_as_df(tile_id)
        coral_count_trend_df.to_excel(writer, sheet_name='CoralCountTrend', index=False)

        species     = tile_info_df.loc[0, 'species']
        map_size    = (tile_info_df.loc[0, 'tab_ncols'], tile_info_df.loc[0, 'tab_nrows'])
        tab_index_list = [(x, y) for y in range(map_size[1]) for x in range(map_size[0])]
        # OSCAR CSV is built from the oldest sample (trend is sorted by batch_time ASC)
        oscar_csv_str = None

        for _, row in coral_count_trend_df.iterrows():
            tile_sample_id = row['tile_sample_id']
            age            = row['age']
            batch_time     = row['batch_time']

            # skip samples not in the DONE tile_sample list
            if len(tile_sample_df[tile_sample_df['id'] == tile_sample_id]) == 0:
                continue

            detected_df = DETECT_DAO.query_detected_objects(tile_sample_id)
            detected_df.drop(columns=['metadata'], inplace=True)
            detected_df.insert(1, 'tile_id',    tile_id)
            detected_df.insert(2, 'batch_time', batch_time)
            detected_df.insert(3, 'age',        age)
            detected_df.insert(4, 'species',    species)
            detected_df['tab_xindex'] = (
                (detected_df['centre_x'] * map_size[0]).clip(upper=map_size[0]-1).astype(int))
            detected_df['tab_yindex'] = (
                (detected_df['centre_y'] * map_size[1]).clip(upper=map_size[1]-1).astype(int))
            sheet_date = batch_time[:10]
            detected_df.to_excel(writer, sheet_name=f'Detect-{sheet_date}', index=False)

            # Tab-level count pivot
            pres = (detected_df
                    .groupby(['tab_xindex', 'tab_yindex', 'present_class'])
                    .size().reset_index()
                    .pivot(index=['tab_xindex', 'tab_yindex'], columns='present_class'))
            coral = (detected_df
                     .groupby(['tab_xindex', 'tab_yindex', 'coral_class'])
                     .size().reset_index()
                     .pivot(index=['tab_xindex', 'tab_yindex'], columns='coral_class'))
            merged = pd.merge(pres, coral, left_index=True, right_index=True)
            merged.columns = [c[1] for c in merged.columns.to_flat_index()]
            merged = (merged.reindex(tab_index_list)
                            .fillna(0).astype(int).reset_index())
            merged.insert(0, 'species',    species)
            merged.insert(1, 'tile_id',    tile_id)
            merged.insert(2, 'batch_time', batch_time)
            merged.insert(3, 'age',        age)
            merged.to_excel(writer, sheet_name=f'Detect-Tabs-{sheet_date}', index=False)
            if oscar_csv_str is None:
                oscar_csv_str = _build_oscar_csv(merged)

            # Count maps
            vt_model = CoralObjectMapModel(tile_sample_id)
            count_map, _ = vt_model.compute_object_count_map(
                CoralObjectMapModelHelper.VISCLASS_CORAL['value'])
            pd.DataFrame(count_map).to_excel(
                writer, sheet_name=f'CM-ALIVE-{sheet_date}', index=False)
            for coral_class in DETECT_DAO.list_coral_classes(tile_sample_id=tile_sample_id):
                count_map, _ = vt_model.compute_object_count_map(coral_class)
                pd.DataFrame(count_map).to_excel(
                    writer, sheet_name=f'CM-{coral_class}-{sheet_date}', index=False)

        writer.close()
        output.seek(0)
        return output.getvalue(), oscar_csv_str
