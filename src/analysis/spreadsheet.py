"""Prevent untrusted text from becoming a formula in spreadsheet exports."""


def csv_safe_cell(value):
    if isinstance(value, str) and value and (value[0] in "=+-@" or value[0].isspace()):
        return "'" + value
    return value


def csv_safe_row(row):
    return {key: csv_safe_cell(value) for key, value in row.items()}
