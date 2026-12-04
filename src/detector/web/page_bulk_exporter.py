# Copyright 2024 - Andrew Kwok Fai LUI,
# Robotics and Autonomous Systems Group, REF, RI
# and the Queensland University of Technology

__author__ = 'Andrew Lui'
__copyright__ = 'Copyright 2024'
__license__ = 'GPL'
__version__ = '1.0'
__email__ = 'ak.lui@qut.edu.au'
__status__ = 'Development'

import io, zipfile
from base64 import b64encode
from datetime import datetime
import pandas as pd
import plotly.express as px
import dash
from dash import html, dcc, Input, Output, State, dash_table, ctx
import dash_bootstrap_components as dbc
from dash.exceptions import PreventUpdate
from cgras_datatools.logging_tools import logger
from detector.model import DETECT_DAO, CONFIG, SystemConfigNames, ClassHierarchyPresentation
from detector.dao_detect import SampleStatusNames
from detector.models.visualize import CoralObjectMapModel, CoralObjectMapModelHelper
from detector.models.heatmap_tools import HeatmapHelper
from detector.tile_results_export import generate_tile_export_files

dash.register_page(__name__)


class BulkExporterPage():
    def __init__(self, app):
        self.app = app
        self.prefix = 'bulk_exp_'
        self._build_layout()
        self._register_callbacks()

    def layout(self):
        return self._layout

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------
    def _build_layout(self):
        p = self.prefix

        species_dropdown = dcc.Dropdown(
            id=p+'species_filter', multi=True,
            placeholder='All species', clearable=True,
            style={'minWidth': '180px'})

        season_dropdown = dcc.Dropdown(
            id=p+'season_filter', multi=True,
            placeholder='All seasons', clearable=True,
            style={'minWidth': '180px'})

        tile_id_input = dcc.Input(
            id=p+'tile_id_filter', type='text',
            placeholder='Tile ID contains…', debounce=True,
            style={'width': '220px', 'height': '36px', 'padding': '4px 8px'})

        date_picker_start = dcc.DatePickerSingle(
            id=p+'date_start', placeholder='Start date',
            clearable=True, display_format='YYYY-MM-DD',
            style={'fontSize': '13px'})

        date_picker_end = dcc.DatePickerSingle(
            id=p+'date_end', placeholder='End date',
            clearable=True, display_format='YYYY-MM-DD',
            style={'fontSize': '13px'})

        filter_row = dbc.Row([
            dbc.Col([html.Label('Species',             className='fw-semibold mb-1'), species_dropdown],  className='col-auto'),
            dbc.Col([html.Label('Season',              className='fw-semibold mb-1'), season_dropdown],   className='col-auto'),
            dbc.Col([html.Label('Tile ID',             className='fw-semibold d-block mb-1'), tile_id_input],     className='col-auto'),
            dbc.Col([html.Label('Capture Start Date',  className='fw-semibold mb-1'), date_picker_start], className='col-auto'),
            dbc.Col([html.Label('Capture End Date',    className='fw-semibold mb-1'), date_picker_end],   className='col-auto'),
        ], className='g-3 align-items-end mb-3')

        columns = [
            {'name': 'Tile ID',         'id': 'tile_id',       'type': 'text'},
            {'name': 'Species',          'id': 'species',       'type': 'text'},
            {'name': 'Season',           'id': 'season',        'type': 'text'},
            {'name': 'Settled On',       'id': 'settle_time',   'type': 'text'},
            {'name': 'DONE Samples',     'id': 'done_count',    'type': 'numeric'},
            {'name': 'Latest Sample',    'id': 'latest_sample', 'type': 'text'},
        ]
        table = dash_table.DataTable(
            id=p+'datatable',
            columns=columns,
            data=[],
            row_selectable='multi',
            selected_rows=[],
            page_action='native',
            page_size=50,
            sort_action='native',
            filter_action='native',
            style_cell={'fontSize': 13, 'textAlign': 'left',
                        'padding': '6px 10px', 'whiteSpace': 'normal'},
            style_header={'fontWeight': 'bold', 'backgroundColor': '#f0f0f0'},
            style_data_conditional=[
                {'if': {'state': 'selected'},
                 'backgroundColor': '#d4edda', 'border': '1px solid #28a745'},
            ],
            style_table={'overflowX': 'auto', 'borderLeft': '1px solid #dee2e6'},
        )

        action_bar = dbc.Row([
            dbc.Col([
                dbc.Button('Select All',   id=p+'select_all_btn',   color='secondary', size='sm', className='me-2'),
                dbc.Button('Deselect All', id=p+'deselect_all_btn', color='secondary', size='sm'),
                dbc.Badge('0 tiles selected', id=p+'selection_badge',
                          color='secondary', className='ms-3 fs-6 align-middle'),
            ], className='col-auto d-flex align-items-center'),
            dbc.Col([
                dbc.Button(
                    'Export Tile Sample Results',
                    id=p+'export_btn', color='success', size='md',
                    disabled=True, className='float-end'),
                dcc.Download(id=p+'download'),
            ], className='col-auto ms-auto'),
        ], className='align-items-center mb-3')

        self._layout = dbc.Container([
            dcc.Store(id=p+'main_panel'),
            dbc.Row(html.H3('Bulk Export — Tile Sample Results', className='mt-3 mb-2')),
            dbc.Row(html.P(
                'Filter tiles by species, season or tile ID, then select which to export. '
                'Each selected tile produces one Excel workbook inside the downloaded ZIP.',
                className='text-muted mb-2')),
            dbc.Card(dbc.CardBody(filter_row), className='mb-3 shadow-sm'),
            action_bar,
            html.Hr(className='mt-0 mb-3'),
            dbc.Row(dbc.Col(table)),
        ], fluid=True)

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------
    def _register_callbacks(self):
        p = self.prefix

        # Populate filter dropdowns once on page load
        self.app.callback(
            [Output(p+'species_filter', 'options'),
             Output(p+'season_filter',  'options')],
            [Input(p+'main_panel', 'id')],
            prevent_initial_call='initial_duplicate'
        )(self._cb_populate_filters())

        # Refresh table when any filter changes
        self.app.callback(
            [Output(p+'datatable', 'data'),
             Output(p+'datatable', 'selected_rows')],
            [Input(p+'species_filter', 'value'),
             Input(p+'season_filter',  'value'),
             Input(p+'tile_id_filter', 'value'),
             Input(p+'date_start',     'date'),
             Input(p+'date_end',       'date')],
            prevent_initial_call='initial_duplicate'
        )(self._cb_update_table())

        # Select / Deselect All
        self.app.callback(
            Output(p+'datatable', 'selected_rows', allow_duplicate=True),
            [Input(p+'select_all_btn',   'n_clicks'),
             Input(p+'deselect_all_btn', 'n_clicks'),
             State(p+'datatable', 'data')],
            prevent_initial_call=True
        )(self._cb_select_all())

        # Badge + export button enable/disable
        self.app.callback(
            [Output(p+'selection_badge', 'children'),
             Output(p+'selection_badge', 'color'),
             Output(p+'export_btn', 'disabled')],
            [Input(p+'datatable', 'selected_rows')]
        )(self._cb_update_badge())

        # Export
        self.app.callback(
            Output(p+'download', 'data'),
            [Input(p+'export_btn', 'n_clicks'),
             State(p+'datatable', 'selected_rows'),
             State(p+'datatable', 'data')],
            prevent_initial_call=True
        )(self._cb_export())

    # ------------------------------------------------------------------
    # Callback implementations
    # ------------------------------------------------------------------
    def _cb_populate_filters(self):
        def populate(_):
            species = [{'label': s, 'value': s}
                       for s in DETECT_DAO.list_species_in_tile_sample()]
            seasons = [{'label': f'{s} Season', 'value': s}
                       for s in DETECT_DAO.list_seasons_in_tile_sample()]
            return species, seasons
        return populate

    def _cb_update_table(self):
        def update_table(species_list, season_list, tile_id_filter, date_start, date_end):
            df = self._query_tiles_summary(species_list, season_list, tile_id_filter, date_start, date_end)
            return df.to_dict('records'), []
        return update_table

    def _cb_select_all(self):
        def select_all(sel_clicks, desel_clicks, data):
            if not data:
                return []
            if ctx.triggered_id == self.prefix + 'select_all_btn':
                return list(range(len(data)))
            return []
        return select_all

    def _cb_update_badge(self):
        def update_badge(selected_rows):
            n = len(selected_rows) if selected_rows else 0
            label = f'{n} tile{"s" if n != 1 else ""} selected'
            colour = 'success' if n > 0 else 'secondary'
            return label, colour, (n == 0)
        return update_badge

    def _cb_export(self):
        def export(n_clicks, selected_rows, data):
            if not n_clicks or not selected_rows or not data:
                raise PreventUpdate
            tile_ids = [data[i]['tile_id'] for i in selected_rows]
            logger.info(f'BulkExporter: exporting {len(tile_ids)} tiles: {tile_ids}')
            try:
                zip_bytes = self._generate_bulk_zip(tile_ids)
            except Exception:
                logger.exception('BulkExporter: ZIP generation failed')
                raise PreventUpdate
            encoded = b64encode(zip_bytes).decode()
            fname = f'bulk_export_{datetime.now().strftime("%Y%m%d_%H%M%S")}.zip'
            return dict(content=encoded, filename=fname, base64=True)
        return export

    # ------------------------------------------------------------------
    # Data helpers
    # ------------------------------------------------------------------
    def _query_tiles_summary(self, species_list, season_list, tile_id_filter,
                             date_start=None, date_end=None):
        """Return one row per tile_id with DONE sample count, filtered."""
        df = DETECT_DAO.query_processed_tile_samples(the_period=0)
        if df is None or len(df) == 0:
            return pd.DataFrame(columns=[
                'tile_id', 'species', 'season', 'settle_time', 'done_count', 'latest_sample'])

        if species_list:
            df = df[df['species'].isin(species_list)]
        if season_list:
            df = df[df['season'].isin(season_list)]
        if tile_id_filter:
            df = df[df['tile_id'].str.contains(tile_id_filter, case=False, na=False)]

        # Date range filters on batch_time (capture date). batch_time is stored as
        # 'YYYY-MM-DD HH:MM:SS'; slicing to [:10] gives an ISO date string for comparison.
        if date_start:
            df = df[df['batch_time'].str[:10] >= date_start]
        if date_end:
            df = df[df['batch_time'].str[:10] <= date_end]

        done_df = df[df['status'] == SampleStatusNames.DONE.value]

        # Summarise per tile_id (keep only tiles with at least one DONE sample)
        done_counts = done_df.groupby('tile_id').size().reset_index(name='done_count')
        if len(done_counts) == 0:
            return pd.DataFrame(columns=[
                'tile_id', 'species', 'season', 'settle_time', 'done_count', 'latest_sample'])

        tile_attrs = df.groupby('tile_id').agg(
            species=('species', 'first'),
            season=('season', 'first'),
            settle_time=('settle_time', 'first'),
            latest_sample=('batch_time', 'max'),
        ).reset_index()

        summary = tile_attrs.merge(done_counts, on='tile_id')
        summary = summary.sort_values(['season', 'species', 'tile_id'])
        return summary.reset_index(drop=True)

    # ------------------------------------------------------------------
    # ZIP / Excel generation
    # ------------------------------------------------------------------
    def _generate_bulk_zip(self, tile_ids: list) -> bytes:
        sink = io.BytesIO()
        with zipfile.ZipFile(sink, mode='w', compression=zipfile.ZIP_DEFLATED) as zf:
            for tile_id in tile_ids:
                for filename, content in generate_tile_export_files(tile_id):
                    try:
                        zf.writestr(f'{tile_id}/{filename}', content)
                    except Exception:
                        logger.exception(f'BulkExporter: failed to pack {filename} for {tile_id}')
                logger.info(f'BulkExporter: packed {tile_id}')
        return sink.getvalue()
