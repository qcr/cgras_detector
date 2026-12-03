# Copyright 2026 - Robotics and Autonomous Systems Group, REF, RI
# and the Queensland University of Technology

__license__ = 'GPL'
__version__ = '1.0'
__status__ = 'Development'

""" The folders of a tile sample (processed output, its results export, and the raw images from the coordinator)
with links to view them in the browser (aux web server) and buttons to open them in the file explorer of the
desktop on this computer.

Usage: create SampleFolderPanel(app, prefix), put get_panel() in the layout, and set the data of the store
whose id is SampleFolderPanel.sample_id_store to a tile_sample_id (or None to clear the panel).
"""

import os
import dash
from dash import html, dcc, Input, Output, State, ctx
import dash_bootstrap_components as dbc
from dash.exceptions import PreventUpdate
from cgras_datatools.logging_tools import logger
from cgras_datatools.desktop_tools import open_folder_in_file_manager
import cgras_datatools.db_tools as db_tools
from detector.model import DETECT_DAO, CONFIG, SystemConfigNames, APP_FILE_MANAGER, CGRAS_DATA_FOLDER
from detector.task_detection import DetectionTaskModel
from detector.tile_results_export import RESULTS_SUBFOLDER


def allowed_roots() -> list:
    """ The folders that may be opened in the file explorer: the detector data folder and the CGRAS data folder """
    return [APP_FILE_MANAGER.get_detector_subfolder(APP_FILE_MANAGER.DATA_SUBFOLDER), CGRAS_DATA_FOLDER]


def get_sample_folders(tile_sample_id: str) -> dict:
    """ The folders of a tile sample and their links on the aux web server; a folder is None if it is not on disk """
    result = {'processed': None, 'results': None, 'raw': None, 'processed_expected': None,
              'processed_href': None, 'results_href': None}
    if not tile_sample_id:
        return result
    processed = DetectionTaskModel.get_cache_folder(tile_sample_id)
    partial = DetectionTaskModel.get_partial_cache_folder(tile_sample_id)
    result['processed_expected'] = processed
    server = f'http://{CONFIG.get(SystemConfigNames.AUX_WEB_HOST, "localhost")}:{CONFIG.get(SystemConfigNames.AUX_WEB_PORT, "8024")}'
    if processed and os.path.isdir(processed):
        result['processed'] = processed
        if partial:
            result['processed_href'] = f'{server}/{partial.rstrip("/")}/?list'
        results = os.path.join(processed, RESULTS_SUBFOLDER)
        if os.path.isdir(results):
            result['results'] = results
            if partial:
                result['results_href'] = f'{server}/{partial.rstrip("/")}/{RESULTS_SUBFOLDER}/'
    # the raw images: the folder of the source images (Original, or Export without camera calibration)
    try:
        row = db_tools.query_for_dict(DETECT_DAO.db_file, 'SELECT file_path FROM source_image WHERE tile_sample_id = ? LIMIT 1',
                                      (tile_sample_id,))
        raw = os.path.dirname(row['file_path']) if row and row.get('file_path') else None
        if raw and os.path.isdir(raw):
            result['raw'] = raw
    except Exception:
        logger.exception(f'get_sample_folders: cannot read the source images of {tile_sample_id}')
    return result


class SampleFolderPanel():
    def __init__(self, app, prefix):
        self.app = app
        self.prefix = prefix = prefix + 'sfp_'
        self.sample_id_store = prefix + 'sample_id'
        explorer_hint = 'Opens in the file explorer on the screen of this computer (cgras_main)'
        small = dict(size='sm', className='me-1 py-0')
        self._panel = html.Div([
            dcc.Store(id=self.sample_id_store),
            dcc.Store(id=prefix+'paths'),
            html.Div([html.Code(id=prefix+'path', style={'wordBreak': 'break-all', 'fontSize': '12px'}),
                      dcc.Clipboard(target_id=prefix+'path', title='Copy the folder path',
                                    style={'display': 'inline-block', 'marginLeft': '6px', 'cursor': 'pointer'})]),
            html.Div([
                html.Small('Browser:', className='text-muted me-1'),
                dbc.Button('Processed Folder', id=prefix+'processed_href', target='view_folder', external_link=True, color='secondary', **small),
                dbc.Button('Results (xlsx, heatmaps)', id=prefix+'results_href', target='view_folder', external_link=True, color='secondary', **small),
                html.Small('File Explorer:', className='text-muted ms-3 me-1', title=explorer_hint),
                dbc.Button('Processed Folder', id=prefix+'os_processed', color='outline-secondary', title=explorer_hint, **small),
                dbc.Button('Results Folder', id=prefix+'os_results', color='outline-secondary', title=explorer_hint, **small),
                dbc.Button('Raw Images Folder', id=prefix+'os_raw', color='outline-secondary', title=explorer_hint, **small),
            ], className='mt-1'),
            html.Div(id=prefix+'message', className='small'),
        ])

        self.app.callback([Output(prefix+'path', 'children'),
                           Output(prefix+'paths', 'data'),
                           Output(prefix+'processed_href', 'href'), Output(prefix+'processed_href', 'disabled'),
                           Output(prefix+'results_href', 'href'), Output(prefix+'results_href', 'disabled'),
                           Output(prefix+'os_processed', 'disabled'), Output(prefix+'os_results', 'disabled'),
                           Output(prefix+'os_raw', 'disabled'),
                           Output(prefix+'message', 'children')],
                          Input(self.sample_id_store, 'data'))(self._cb_update())
        self.app.callback(Output(prefix+'message', 'children', allow_duplicate=True),
                          [Input(prefix+'os_processed', 'n_clicks'), Input(prefix+'os_results', 'n_clicks'),
                           Input(prefix+'os_raw', 'n_clicks'), State(prefix+'paths', 'data')],
                          prevent_initial_call=True)(self._cb_open())

    def get_panel(self):
        return self._panel

    def _cb_update(self):
        def update(tile_sample_id):
            folders = get_sample_folders(tile_sample_id)
            path = folders['processed'] or folders['processed_expected'] or ''
            message = ''
            if tile_sample_id and not folders['processed']:
                message = html.Span('The processed folder of this tile sample is not on this computer (not processed yet, or archived).',
                                    className='text-danger')
            paths = {k: folders[k] for k in ('processed', 'results', 'raw')}
            return (path, paths,
                    folders['processed_href'], folders['processed_href'] is None,
                    folders['results_href'], folders['results_href'] is None,
                    folders['processed'] is None, folders['results'] is None, folders['raw'] is None, message)
        return update

    def _cb_open(self):
        def open_folder(n_processed, n_results, n_raw, paths):
            if not paths or not ctx.triggered_id or not (n_processed or n_results or n_raw):
                raise PreventUpdate
            key = {'os_processed': 'processed', 'os_results': 'results', 'os_raw': 'raw'}[ctx.triggered_id[len(self.prefix):]]
            folder = paths.get(key)
            if not folder:
                return html.Span('The folder is not on this computer.', className='text-danger')
            ok, message = open_folder_in_file_manager(folder, allowed_root=allowed_roots())
            return html.Span(message, className='text-success' if ok else 'text-danger')
        return open_folder
