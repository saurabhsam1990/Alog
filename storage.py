"""
storage.py - one place for the data the dashboard and the background worker SHARE
(tracked stocks, alert memory, worker heartbeat).

Two free backends:
  LocalStore   JSON files in a folder. Good when worker and dashboard run on the same machine.
  SheetsStore  A Google Sheet. Good when the worker runs on your PC/VM and the dashboard on
               Streamlit Cloud: both read and write the same sheet, and the data survives restarts.
               You can even edit it by hand: each stored item is one row (key | json).

Each dataset ("tracked", "alert_state", "heartbeat") is a dict of key -> JSON-able value.
"""
import json
import os
from pathlib import Path


class LocalStore:
    kind = "local files"

    def __init__(self, folder):
        self.folder = Path(folder)

    def _path(self, name):
        return self.folder / f"{name}.json"

    def load(self, name):
        try:
            data = json.loads(self._path(name).read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def save(self, name, data):
        try:
            tmp = self._path(name).with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
            os.replace(tmp, self._path(name))          # atomic: a reader never sees half a file
        except Exception:
            pass                                       # read-only folder: keep running

    def update(self, name, fn):
        """load -> fn(data) edits it -> save. Keeps the window for conflicts as short as possible."""
        data = self.load(name)
        fn(data)
        self.save(name, data)
        return data


class SheetsStore(LocalStore):
    kind = "Google Sheet"

    def __init__(self, sheet_id, creds):
        import gspread
        self._gspread = gspread
        gc = gspread.service_account_from_dict(creds)
        self.sh = gc.open_by_key(sheet_id)
        self._ws = {}

    def _worksheet(self, name):
        if name not in self._ws:
            try:
                ws = self.sh.worksheet(name)
            except self._gspread.WorksheetNotFound:
                ws = self.sh.add_worksheet(title=name, rows=300, cols=2)
            self._ws[name] = ws
        return self._ws[name]

    def load(self, name):
        data = {}
        for row in self._worksheet(name).get_all_values():
            if len(row) >= 2 and row[0] and row[0] != "key":
                try:
                    data[row[0]] = json.loads(row[1])
                except Exception:
                    pass
        return data

    def save(self, name, data):
        ws = self._worksheet(name)
        values = [["key", "json"]] + [[k, json.dumps(v)] for k, v in data.items()]
        ws.update(range_name="A1", values=values)                      # overwrite first (never an empty sheet) ...
        ws.batch_clear([f"A{len(values) + 1}:B5000"])                  # ... then drop leftover rows


def make_store(folder, sheet_id=None, creds=None):
    """Google Sheet when configured, otherwise local files. creds: dict or JSON text."""
    if sheet_id and creds:
        if isinstance(creds, str):
            creds = json.loads(creds)
        return SheetsStore(sheet_id, dict(creds))
    return LocalStore(folder)


def store_from_env(folder):
    """For the worker: GSHEET_ID + GCP_SERVICE_ACCOUNT_JSON (text) or GCP_SERVICE_ACCOUNT_FILE (path)."""
    sheet_id = os.environ.get("GSHEET_ID")
    creds = os.environ.get("GCP_SERVICE_ACCOUNT_JSON")
    path = os.environ.get("GCP_SERVICE_ACCOUNT_FILE")
    if not creds and path:
        creds = Path(path).read_text(encoding="utf-8")
    return make_store(folder, sheet_id, creds)
