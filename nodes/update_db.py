#!/usr/bin/env python3

# Copyright 2024 - Andrew Kwok Fai LUI,
# Robotics and Autonomous Systems Group, REF, RI
# and the Queensland University of Technology

__author__ = "Andrew Lui"
__copyright__ = "Copyright 2024"
__license__ = "GPL"
__version__ = "1.0"
__email__ = "ak.lui@qut.edu.au"
__status__ = "Development"

import json
import os
import sys
import traceback

from cgras_datatools import db_tools

from detector.database_file import DBFile
from detector.model import APP_FILE_MANAGER, DETECT_DBFM, NUM_TABS, DetectorDAO, logger

DETECT_DBFILE = os.path.join(APP_FILE_MANAGER.database_folder, "detector.db")


# function to change database table definitions based on release 0.6.0 to a new release
def run_update_table_definitions_060():
    sql_list = [
        # 'ALTER TABLE detected_object RENAME COLUMN contour_size TO contour_area',
        "ALTER TABLE detected_object ADD COLUMN contour_area real DEFAULT NULL",
        "ALTER TABLE detected_object ADD COLUMN confidence real DEFAULT NULL",
        "ALTER TABLE detected_object ADD COLUMN metadata text DEFAULT NULL",
        "ALTER TABLE yolo_model ADD COLUMN predict_params_yaml text DEFAULT NULL",
        "ALTER TABLE yolo_model ADD COLUMN keep_object_filter_yaml text DEFAULT NULL",
    ]
    for sql in sql_list:
        try:
            logger.info(f"Update: {sql}")
            db_tools.update(DETECT_DBFILE, sql)
        except:
            logger.warning(f"Error occurred in DB table update")
            traceback.print_exc()
    logger.info(f"Update DB tables completed")


def run_update_tile_sample():
    sql = "UPDATE tile_sample SET metadata = ?"
    metadata = {
        "num_tabs": list(NUM_TABS),
        "tile_size": [280, 280],
        "frame_size": [295, 295],
    }
    metadata = json.dumps(metadata)
    try:
        logger.info(f"Update: {sql}")
        db_tools.update(DETECT_DBFILE, sql, (metadata,))
    except:
        logger.warning(f"Error occurred in DB table update")
        traceback.print_exc()
    logger.info(f"Update DB tables completed")


# ------------------------------------------------
# The main program for running a command line
# program for executing sql statements
if __name__ == "__main__":
    print(f"""
        (E): Exit
        (1): Update Table Schema
        (2): Update Tile Sample Metadata
        """)
    command = input("Select Update: ")
    if command == "E":
        sys.exit()
    elif command == "1":
        run_update_table_definitions_060()
    elif command == "2":
        run_update_tile_sample()
