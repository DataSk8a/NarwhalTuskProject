import numpy as np

def interpolate(row):
    n = len(np.nan_to_num(row, nan = 1))
    x = np.arange(n)
    mask = ~np.isnan(row)
    interp_vals = np.interp(x, x[mask], row[mask])
    return interp_vals

def treat_nans(data):
    data = np.array(data, dtype=float)
    result = data.copy()

    for row in range(len(data)):
        if not np.isnan(data[row][0]) and not np.isnan(data[row][-1]):
            ### check if the edges are nans, then we assume they are the scan edges.
            result[row] = interpolate(data[row])
        else:
            result[row] = np.nan_to_num(data[row], nan=0)

    assert np.isnan(result).sum() == 0
    return result