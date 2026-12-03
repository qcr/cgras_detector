# Copyright 2024 - Andrew Kwok Fai LUI, 
# Robotics and Autonomous Systems Group, REF, RI
# and the Queensland University of Technology

__author__ = 'Andrew Lui'
__copyright__ = 'Copyright 2024'
__license__ = 'GPL'
__version__ = '1.0'
__email__ = 'ak.lui@qut.edu.au'
__status__ = 'Development'

import shutil
import pandas as pd
# dash modules
import dash
from dash import html, dcc, Input, Output, State, dash_table, ctx
import dash_bootstrap_components as dbc
from dash.exceptions import PreventUpdate
from detector.model import DETECT_DAO
from detector.dao_detect import SampleStatusNames
from detector.web.blocks.sample_folders import SampleFolderPanel

class CoralCountTileInfoBlock():
    def __init__(self, app, prefix):
        self.app = app 
        self.prefix = prefix = prefix + 'drs_'
        self.update_info_id = prefix + 'update_info'
        # --- define widgets 
        self._title_badge = dbc.Badge(id=self.prefix+'_tile_id_message', className='ms-1 me-2', color='white', text_color='primary')
        self._tileinfo_datatable = dash_table.DataTable(id=prefix+'tileinfo_datatable', row_selectable=False, cell_selectable=False)
        self._detect_summary_datatable = dash_table.DataTable(id=prefix+'detect_summary_datatable', row_selectable=False, cell_selectable=False)
        self._update_info_store = dcc.Store(id=self.update_info_id)
        # the folders of a tile sample of this tile (a tile has one sample per imaging session)
        self._sample_folder_panel = SampleFolderPanel(app, prefix)
        self._sample_dropdown = dcc.Dropdown(id=prefix+'sample_dropdown', clearable=False, placeholder='Select a tile sample (imaging session)')
        self._folders_card = dbc.Card(dbc.CardBody([
            dbc.Row([
                dbc.Col(html.Small(html.B('TILE SAMPLE FOLDERS')), className='col-auto'),
                dbc.Col(self._sample_dropdown, className='col-6 text-start small'),
            ], className='align-items-center justify-content-center mb-1 g-2'),
            self._sample_folder_panel.get_panel(),
        ], className='py-2'), className='mb-2 mx-auto col-12 text-center')
        self._panel = html.Div([
            self._update_info_store,
            html.H3(self._title_badge),
            self._folders_card,
            dbc.Row([
                dbc.Col([
                    html.H4(dbc.Badge('INFO', className='ms-1 me-2', color='white', text_color='secondary')),
                    self._tileinfo_datatable], className='col-6'),
                dbc.Col([ 
                    html.H4(dbc.Badge('SAMPLE STATISTICS', className='ms-1 me-2', color='white', text_color='secondary')),
                    self._detect_summary_datatable], className='col-6'),                
                ], className='mx-auto col-12'),
            ], 
            className='text-center')
    
        self.app.callback([Output(self.prefix+'tileinfo_datatable', 'data'),
                           Output(self.prefix+'detect_summary_datatable', 'data'),
                           Output(self.prefix+'_tile_id_message', 'children')],
            [Input(self.update_info_id, 'data')], prevent_initial_call=True, allow_duplicate=True)(self._update_datatable())   
        self.app.callback([Output(prefix+'sample_dropdown', 'options'), Output(prefix+'sample_dropdown', 'value')],
            [Input(self.update_info_id, 'data')], prevent_initial_call=True)(self._update_sample_dropdown())
        self.app.callback(Output(self._sample_folder_panel.sample_id_store, 'data'),
            [Input(prefix+'sample_dropdown', 'value')], prevent_initial_call=True)(lambda tile_sample_id: tile_sample_id)
        
    def register_trigger(self, trigger_id:str):
        # define callbacks for the datatable data
        self.app.callback([Output(self.update_info_id, 'data')],
            [Input(trigger_id, 'data')], prevent_initial_call=True, allow_duplicate=True)(self._update_panel())   
        
    def get_panel(self):
        return self._panel
    
    def _get_model(self, tile_id):
        tile_model = DETECT_DAO.get_tile_info_from_tile_sample_as_df(tile_id)
        tile_sample_stat_model = DETECT_DAO.get_tile_sample_stat_as_df(tile_id)
        message = f'TILE ID: {tile_id}'
        return tile_model, tile_sample_stat_model, message

    # callback
    def _update_datatable(self):
        def update_datatable(tile_id):
            if tile_id is None:
                raise PreventUpdate
            tile_model, tile_sample_stat_model, message = self._get_model(tile_id)
            return (tile_model.to_dict('records'), tile_sample_stat_model.to_dict('records'), message,)
        return update_datatable 
    
    def _update_panel(self):
        def update_panel(tile_id):
            if tile_id is None:
                raise PreventUpdate
            return (tile_id,)
        return update_panel

    # the tile samples of the tile, newest first; the latest DONE sample is selected
    def _update_sample_dropdown(self):
        def update_sample_dropdown(tile_id):
            if tile_id is None:
                raise PreventUpdate
            df = DETECT_DAO.list_tile_samples_of_tile_id(tile_id)
            if df is None or len(df) == 0:
                return [], None
            df = df.sort_values('batch_time', ascending=False)
            options, selected = [], None
            for _, row in df.iterrows():
                try:
                    status = SampleStatusNames(row['status']).name
                except Exception:
                    status = str(row['status'])
                options.append({'label': f'{str(row["batch_time"])[:16]}  |  {row["batch_id"]}  |  {status}', 'value': row['id']})
                if selected is None and row['status'] == SampleStatusNames.DONE.value:
                    selected = row['id']
            return options, selected or options[0]['value']
        return update_sample_dropdown
