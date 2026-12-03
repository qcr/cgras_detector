# Copyright 2024 - Andrew Kwok Fai LUI, 
# Robotics and Autonomous Systems Group, REF, RI
# and the Queensland University of Technology

__author__ = 'Andrew Lui'
__copyright__ = 'Copyright 2024'
__license__ = 'GPL'
__version__ = '1.0'
__email__ = 'ak.lui@qut.edu.au'
__status__ = 'Development'

import base64, io, os, yaml, traceback
import pandas as pd
import dash
from dash import html, dcc, callback, Input, Output, State, dash_table, ctx
import dash_bootstrap_components as dbc
# project modules
from dash.exceptions import PreventUpdate
from cgras_datatools.logging_tools import logger
from detector.model import DETECT_DAO


# the documentation of the spec file format and an example file (cgras_detector/docs)
_DOCS_FOLDER = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..', 'docs'))
FORMAT_DOC_FILE = os.path.join(_DOCS_FOLDER, 'TILE_SAMPLE_YAML_FORMAT.md')
EXAMPLE_FILE = os.path.join(_DOCS_FOLDER, 'tile_samples', 'tile_sample_spec_example.yaml')

FOLDER_SEARCH_HELP = ('Searches the folder and all its subfolders for tile sample spec files: *.yaml or *.yml files whose '
                      'top level has tile_id, batch_id and images. Other files (images, coordinator metadata yaml files, '
                      'detector output) are skipped and not uploaded, so a whole season folder can be selected.')

# Browser-side folder search: walks a selected or dropped folder recursively, reads only .yaml/.yml files,
# keeps those whose top level has tile_id, batch_id and images, and passes their text to the store.
# The per-image metadata (<id>_<x>_<y>.yaml) and Tile_*.yaml files of the coordinator are skipped by name.
_FOLDER_SEARCH_JS = """
function(areaId) {
    const ids = {area: areaId, input: '@P@folder_input', store: '@P@folder_scan', status: '@P@folder_status'};
    const YAML_RE = /\.ya?ml$/i;
    const SKIP_NAME_RE = [/_\d+_\d+\.ya?ml$/i, /^Tile_.*\.ya?ml$/i, /^params\.ya?ml$/i];
    const SPEC_RE = [/^tile_id\s*:/m, /^batch_id\s*:/m, /^images\s*:/m];
    const MAX_BYTES = 5 * 1024 * 1024;
    const setStatus = (text) => window.dash_clientside.set_props(ids.status, {children: text});
    async function scan(candidates, totalFiles, root) {
        const matched = [];
        let checked = 0, skipped = 0;
        for (const c of candidates) {
            if (SKIP_NAME_RE.some(r => r.test(c.name))) { skipped++; continue; }
            const file = await c.getFile();
            checked++;
            if (file.size > MAX_BYTES) { skipped++; continue; }
            const text = await file.text();
            if (SPEC_RE.every(r => r.test(text))) { matched.push({path: c.path, text: text}); } else { skipped++; }
            if (checked % 100 === 0) {
                setStatus('Searching... ' + checked + ' yaml files read, ' + matched.length + ' tile sample spec files found');
            }
        }
        setStatus('');
        window.dash_clientside.set_props(ids.store, {data: {files: matched, total_files: totalFiles,
            yaml_files: candidates.length, skipped_yaml: skipped, root: root, time: Date.now()}});
    }
    function hook(tries) {
        const area = document.getElementById(ids.area);
        if (!area) { if (tries < 50) { setTimeout(() => hook(tries + 1), 100); } return; }
        if (area.dataset.hooked) { return; }
        area.dataset.hooked = '1';
        // a hidden folder picker (Dash has no file input component)
        const input = document.createElement('input');
        input.type = 'file';
        input.multiple = true;
        input.id = ids.input;
        input.style.display = 'none';
        area.appendChild(input);
        input.setAttribute('webkitdirectory', '');
        input.setAttribute('directory', '');
        input.addEventListener('change', () => {
            const files = Array.from(input.files);
            const candidates = files.filter(f => YAML_RE.test(f.name)).map(f => (
                {name: f.name, path: f.webkitRelativePath || f.name, getFile: () => Promise.resolve(f)}));
            const root = files.length && files[0].webkitRelativePath ? files[0].webkitRelativePath.split('/')[0] : '';
            input.value = '';
            setStatus('Searching ' + files.length + ' files...');
            scan(candidates, files.length, root);
        });
        area.addEventListener('click', (e) => { if (e.target !== input) { input.click(); } });
        area.addEventListener('dragover', (e) => { e.preventDefault(); area.style.backgroundColor = '#e9f2ff'; });
        area.addEventListener('dragleave', () => { area.style.backgroundColor = ''; });
        area.addEventListener('drop', async (e) => {
            e.preventDefault();
            area.style.backgroundColor = '';
            // read the entries now: the drop data is cleared once this handler awaits
            const entries = Array.from(e.dataTransfer.items || []).map(i => i.webkitGetAsEntry ? i.webkitGetAsEntry() : null).filter(x => x);
            const candidates = [];
            let total = 0;
            async function walk(entry, prefix) {
                if (entry.isFile) {
                    total++;
                    if (YAML_RE.test(entry.name)) {
                        candidates.push({name: entry.name, path: prefix + entry.name,
                                         getFile: () => new Promise((res, rej) => entry.file(res, rej))});
                    }
                } else if (entry.isDirectory) {
                    const reader = entry.createReader();
                    let batch;
                    do {
                        batch = await new Promise((res, rej) => reader.readEntries(res, rej));
                        for (const child of batch) { await walk(child, prefix + entry.name + '/'); }
                    } while (batch.length);
                }
            }
            setStatus('Searching the dropped folder(s)...');
            for (const entry of entries) { await walk(entry, ''); }
            scan(candidates, total, entries.map(x => x.name).join(', '));
        });
    }
    hook(0);
    return window.dash_clientside.no_update;
}
"""


def _read_text(path) -> str:
    try:
        with open(path) as f:
            return f.read()
    except OSError as e:
        logger.warning(f'TileSampleImportFileBlock: cannot read {path}: {e}')
        return f'The format document could not be read ({path}).'


class TileSampleImportFileBlock():
    def __init__(self, app, prefix):
        self.app = app
        prefix = prefix + 'tsif_'
        # define widgets
        self._toast = dbc.Toast(id=prefix+'toast', is_open=False, duration=5000, icon='danger', header='Message',
                                style={'position': 'fixed', 'top': '15%', 'left': '50%', 'width': 640, 'transform': 'translate(-50%, -50%)'})
        # define tile sample spec import panel
        self.file_upload_area = dcc.Upload(id=prefix+'file_import_area', children=html.Div([
            'Drag and Drop or ', html.A('Select a tile sample spec file (*.yaml, *.yml)')]), style={
            'width': '90%', 'height': '60px', 'lineHeight': '60px',
            'borderWidth': '1px', 'borderStyle': 'dashed', 'borderRadius': '5px',
            'textAlign': 'center', 'margin': '10px'}, multiple=False, accept='.yaml,.yml')
        
        # define bulk folder import widgets: a folder is searched recursively in the browser (see _FOLDER_SEARCH_JS)
        # and only the text of the tile sample spec files found is sent to the server
        self.folder_upload_area = html.Div(id=prefix+'folder_drop_area', children=[
            'Drag and Drop a folder or ', html.A('Select a folder to search for tile sample spec files (*.yaml, *.yml)',
                                                 style={'pointerEvents': 'none', 'color': '#0d6efd', 'textDecoration': 'underline'}),
        ], style={'width': '90%', 'minHeight': '60px', 'lineHeight': '60px', 'cursor': 'pointer',
                  'borderWidth': '1px', 'borderStyle': 'dashed', 'borderRadius': '5px',
                  'textAlign': 'center', 'margin': '10px'})
        self.bulk_confirm_modal = dbc.Modal(id=prefix+'bulk_confirm_modal', children=[
                dbc.ModalHeader(dbc.ModalTitle('Bulk Import Tile Sample Spec Files')),
                dbc.ModalBody(children=[
                    html.P(id=prefix+'bulk_confirm_textbox'),
                    dash_table.DataTable(id=prefix+'bulk_table', page_size=12, style_cell={'textAlign': 'left', 'whiteSpace': 'normal', 'height': 'auto'},
                                         columns=[{'name': 'File', 'id': 'file'}, {'name': 'Tile sample', 'id': 'tile_sample'},
                                                  {'name': 'Status', 'id': 'status'}],
                                         style_data_conditional=[{'if': {'filter_query': '{status} != "ready"'}, 'color': '#b02a37'}]),
                    html.Div(id=prefix+'bulk_confirm_button_panel', children=[
                        dbc.Button('Confirm', id=prefix+'bulk_confirm_button', n_clicks=0, className='me-3'),
                        dbc.Button('Cancel', id=prefix+'bulk_cancel_button', n_clicks=0, color='secondary'),
                    ], className='text-center mt-3', style={'display': 'block'}),
                ]),
            ], size='lg', is_open=False)

        # define tile sample confirm panel
        self.confirm_modal = dbc.Modal(id=prefix+'confirm_modal', children=[
                dbc.ModalHeader(dbc.ModalTitle(id=prefix+'confirm_modal_title')),
                dbc.ModalBody(children=[html.P(id=prefix+'confirm_modal_textbox', className='text-danger'),
                                        dash_table.DataTable(id=prefix+'confirm_modal_table', style_cell={'textAlign': 'left'},),
                                        html.Div(id=prefix+'confirm_modal_button_panel', children=[
                                            dbc.Button('Confirm', id=prefix+'confirm_button', n_clicks=0, className='me-3'), 
                                            dbc.Button('Cancel', id=prefix+'cancel_button', n_clicks=0, color='secondary'),], 
                                        className='text-center, mt-3', style={'display': 'block'}),
                                        ]),
                html.P('Note: The tile sample import process will run in the background and will take some time to complete.', className='mt-3 text-danger'),
            ], size='xl', is_open=False,)  
        
        self._panel = dbc.Col([
                dcc.Store(id=prefix+'imported_content'),
                dcc.Store(id=prefix+'bulk_imported_content'),
                html.H4(dbc.Badge('IMPORT TILE SAMPLE FROM SPEC YAML FILE', className='ms-1 me-2', color='white', text_color='secondary')),
                html.P(['Select the yaml file that specifies the images of a tile sample. ',
                        dbc.Button('Spec file format and example', id=prefix+'format_link', color='link', className='p-0 align-baseline')],
                       style={'display': 'inline-block'}),
                self.file_upload_area,
                html.Hr(),
                html.P('Or import every tile sample spec file in a folder and its subfolders:', className='mb-0'),
                html.P(FOLDER_SEARCH_HELP, className='small text-muted mb-0'),
                self.folder_upload_area,
                html.P(id=prefix+'folder_status', className='small text-primary'),
                dcc.Store(id=prefix+'folder_scan'),
                dcc.Store(id=prefix+'folder_hook'),
                dcc.Download(id=prefix+'example_download'),
                dbc.Modal(id=prefix+'format_modal', children=[
                    dbc.ModalHeader(dbc.ModalTitle('Tile Sample Spec Yaml File Format')),
                    dbc.ModalBody([
                        dbc.Button('Download example file (tile_sample_spec_example.yaml)', id=prefix+'example_button', color='primary', className='mb-3'),
                        dcc.Markdown(id=prefix+'format_markdown', className='text-start'),
                    ]),
                ], size='xl', is_open=False, scrollable=True),
                self._toast,
                self.confirm_modal,
                self.bulk_confirm_modal,
            ], className='mx-auto text-center')   
                 
        # --- setup callbacks
        # callback setup for the tile sample import area and confirm dialog
        self.app.callback([Output(prefix+'toast', 'is_open', allow_duplicate=True),
                           Output(prefix+'toast', 'children', allow_duplicate=True),
                           Output(prefix+'confirm_modal', 'is_open', allow_duplicate=True),],
                        [Input(prefix+'confirm_button', 'n_clicks'),
                        Input(prefix+'cancel_button', 'n_clicks'),
                        State(prefix+'imported_content', 'data')], 
            prevent_initial_call=True)(self._file_import_confirmed())

        # callback setup for the bulk multi-file import
        self.app.callback([Output(prefix+'bulk_confirm_modal', 'is_open', allow_duplicate=True),
                           Output(prefix+'bulk_confirm_textbox', 'children'),
                           Output(prefix+'bulk_confirm_button_panel', 'style'),
                           Output(prefix+'bulk_imported_content', 'data'),
                           Output(prefix+'bulk_table', 'data'),],
                        [Input(prefix+'folder_scan', 'data'),],
            prevent_initial_call=True)(self._bulk_files_received())
        # attach the folder search to the drop area whenever the block is rendered
        self.app.clientside_callback(_FOLDER_SEARCH_JS.replace('@P@', prefix),
                                     Output(prefix+'folder_hook', 'data'), Input(prefix+'folder_drop_area', 'id'))
        # the format document and the example file
        self.app.callback([Output(prefix+'format_modal', 'is_open'), Output(prefix+'format_markdown', 'children')],
                          Input(prefix+'format_link', 'n_clicks'), prevent_initial_call=True)(
            lambda n: (True, _read_text(FORMAT_DOC_FILE)) if n else (dash.no_update, dash.no_update))
        self.app.callback(Output(prefix+'example_download', 'data'),
                          Input(prefix+'example_button', 'n_clicks'), prevent_initial_call=True)(
            lambda n: dcc.send_file(EXAMPLE_FILE) if n and os.path.isfile(EXAMPLE_FILE) else dash.no_update)

        self.app.callback([Output(prefix+'toast', 'is_open', allow_duplicate=True),
                           Output(prefix+'toast', 'children', allow_duplicate=True),
                           Output(prefix+'bulk_confirm_modal', 'is_open', allow_duplicate=True),],
                        [Input(prefix+'bulk_confirm_button', 'n_clicks'),
                         Input(prefix+'bulk_cancel_button', 'n_clicks'),
                         State(prefix+'bulk_imported_content', 'data')],
            prevent_initial_call=True)(self._bulk_import_confirmed())
     
        self.app.callback([Output(prefix+'confirm_modal', 'is_open', allow_duplicate=True),
                           Output(prefix+'confirm_modal_title', 'children'),
                           Output(prefix+'confirm_modal_table', 'data'),
                           Output(prefix+'confirm_modal_textbox', 'children'),
                           Output(prefix+'confirm_modal_button_panel', 'style'),
                           Output(prefix+'imported_content', 'data'),
                            Output(prefix+'file_import_area', 'contents'),  # essential to clear the uploaded_content to accept another upload file
                            Output(prefix+'file_import_area', 'filename'),],   # essential to clear the uploaded_content to accept another upload file
            [   Input(prefix+'file_import_area', 'contents'),
                State(prefix+'file_import_area', 'filename'),
                State(prefix+'file_import_area', 'last_modified'),
                # State('tile_upload_worksheet_checklist', 'value')
            ], 
            prevent_initial_call=True)(self._file_import_received())
    
    def get_panel(self):
        return self._panel

    # define callback functions
    def _file_import_confirmed(self): 
        def file_import_confirmed(confirm_button, cancel_button, tile_sample_data):
            button_id = ctx.triggered_id if ctx.triggered_id is not None else 'No clicks yet'
            if button_id.endswith('confirm_button'):
              
                result = DETECT_DAO.import_tile_sample_yaml(tile_sample_data)
                if result:
                    message = 'Import tile sample successful'
                else:
                    message = 'Import tile sample failed'
                return (True, message, False) 
            elif button_id.endswith('cancel_button'):
                
                return (False, ' ', False) 
        return file_import_confirmed  
     
    # the callback for import tile sample yaml file
    def _file_import_received(self): 
        def file_import_received(contents, filename, last_modified):       
            uploaded = {'contents': contents, 'filename': filename, 'last_modified': last_modified}
            content_type, content_string = contents.split(',')
            try:
                decoded = base64.b64decode(content_string)
                tile_sample_data = yaml.load(io.BytesIO(decoded), Loader=yaml.Loader)
                
                # validate the input and obtain the model for the confirm dialog
                is_valid, model = DETECT_DAO.validate_tile_sample_import(tile_sample_data)
                if not is_valid:
                    message = 'One or more problems have been found in the tile sample spec yaml file.'
                    return (True, 'Error in the uploaded file', model.to_dict('records'), message, {'display': 'none'}, tile_sample_data, None, None,)  
                else:
                    return (True, 'Confirm to import this tile sample', model.to_dict('records'), None, {'display': 'block'}, tile_sample_data, None, None,) 
            except Exception as e:
                traceback.print_exc()
                return (True, 'Unrecognized import file format', None, None, {'display': 'none'}, None, None, None,) 
        return file_import_received

    def _bulk_files_received(self):
        def bulk_files_received(scan):
            if not scan:
                raise PreventUpdate
            files = scan.get('files') or []
            searched = (f'Searched {scan.get("total_files", 0)} files in "{scan.get("root", "")}": {scan.get("yaml_files", 0)} yaml files, '
                        f'{len(files)} tile sample spec files.')
            if not files:
                return (True, searched + ' Nothing to import.', {'display': 'none'}, None, [])
            parsed, rows = [], []
            for entry in files:
                path = entry.get('path', '')
                try:
                    tile_sample_data = yaml.safe_load(entry.get('text', ''))
                    if not isinstance(tile_sample_data, dict):
                        raise ValueError('not a yaml mapping')
                except Exception as e:
                    rows.append({'file': path, 'tile_sample': '', 'status': f'cannot be read: {(str(e).splitlines() or [""])[0]}'})
                    continue
                tile_sample = f'{tile_sample_data.get("tile_id")}_{tile_sample_data.get("batch_id")}'
                try:
                    is_valid, model = DETECT_DAO.validate_tile_sample_import(tile_sample_data)
                except Exception as e:
                    logger.exception(f'bulk import: validation of {path} failed')
                    is_valid, model = False, None
                    rows.append({'file': path, 'tile_sample': tile_sample, 'status': f'invalid: {e}'})
                    continue
                if is_valid:
                    parsed.append(tile_sample_data)
                    rows.append({'file': path, 'tile_sample': tile_sample, 'status': 'ready'})
                else:
                    errors = list(model['Errors']) if model is not None and 'Errors' in model else []
                    first = errors[0] if errors else 'invalid'
                    more = f' (+{len(errors) - 1} more)' if len(errors) > 1 else ''
                    rows.append({'file': path, 'tile_sample': tile_sample, 'status': f'{first}{more}'})
            rows.sort(key=lambda r: (r['status'] != 'ready', r['file']))
            message = f'{searched} {len(parsed)} ready to import, {len(rows) - len(parsed)} will be skipped.'
            return (True, message, {'display': 'block' if parsed else 'none'}, parsed, rows)
        return bulk_files_received

    def _bulk_import_confirmed(self):
        def bulk_import_confirmed(confirm_button, cancel_button, bulk_data):
            button_id = ctx.triggered_id if ctx.triggered_id is not None else 'No clicks yet'
            if button_id.endswith('bulk_confirm_button'):
                if not bulk_data:
                    return (True, 'No data to import.', False)
                success_count, fail_count = 0, 0
                for tile_sample_data in bulk_data:
                    try:
                        is_valid, _ = DETECT_DAO.validate_tile_sample_import(tile_sample_data)
                        if not is_valid:
                            fail_count += 1
                            continue
                        result = DETECT_DAO.import_tile_sample_yaml(tile_sample_data)
                        if result:
                            success_count += 1
                        else:
                            fail_count += 1
                    except Exception:
                        traceback.print_exc()
                        fail_count += 1
                message = (f'Bulk import complete: {success_count} succeeded, {fail_count} failed '
                           f'out of {len(bulk_data)} file(s).')
                return (True, message, False)
            elif button_id.endswith('bulk_cancel_button'):
                return (False, ' ', False)
        return bulk_import_confirmed