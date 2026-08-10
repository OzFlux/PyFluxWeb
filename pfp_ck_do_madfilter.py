def do_madfilter(cf, ds, section, label, code=24):
    """
    Purpose:
     Apply the MAD filter used in ONEFlux, see Pastorello et al 2020 and
     Papale et al 2006 for details.
    Some notes:
     Pastorello et al 2020 give the Fsd threshold for day/nught as 20 W/m^2
     but qc_auto uses 12 W/m^2.  qc_auto runs the MAD check 3 times with
     zfc values of 4.0, 5.5 and 7.0 but only the results from zfc=5.5
     are used.
    Usage:
    Side effects:
    Author: PRI
    Date: January 2024
    """
    # check that the MAD filter has been requested for this series
    if "MADCheck" not in list(cf[section][label].keys()):
        return
    # get the variable t be filtered
    if label not in list(ds.root["Variables"].keys()):
        msg = "  " + label + " not found, skipping MADCheck ..."
        logger.warning(msg)
        return
    var = pfp_utils.GetVariable(ds, label)
    # return if the MAD filter has already been applied to this variable
    if "MAD filter" in var["Attr"]:
        msg = " MAD filter already applied to " + label
        logger.warning(msg)
        return
    msg = " Applying the MAD (despike) filter to " + label
    logger.info(msg)
    # get the MAD filter options
    info = {"ApplyMADFilter": {"Options": {}, "Variables": [label], "General": {}}}
    inao = info["ApplyMADFilter"]["Options"]
    opt = pfp_utils.get_keyvaluefromcf(cf, [section, label, "MADCheck"], "Fsd_threshold", default=12)
    inao["Fsd_threshold"] = float(opt)
    opt = pfp_utils.get_keyvaluefromcf(cf, [section, label, "MADCheck"], "window_size", default=13)
    inao["window_size"] = int(float(opt))
    opt = pfp_utils.get_keyvaluefromcf(cf, [section, label, "MADCheck"], "zfc", default=5.5)
    inao["zfc"] = float(opt)
    opt = pfp_utils.get_keyvaluefromcf(cf, [section, label, "MADCheck"], "edge_threshold", default="20,80")
    if "," in opt:
        pctl1 = float(opt.split(",")[0])
        pctl2 = float(opt.split(",")[1])
        a = numpy.ma.compressed(var["Data"])
        edge_threshold = abs(numpy.percentile(a, pctl2) - numpy.percentile(a, pctl1))
    else:
        edge_threshold = float(opt)
    inao["edge_threshold"] = float(edge_threshold)
    # add general options
    inag = info["ApplyMADFilter"]["General"]
    inag["nc_nrecs"] = int(ds.root["Attributes"]["nc_nrecs"])
    inag["time_step"] = int(ds.root["Attributes"]["time_step"])
    inag["processing_level"] = str(ds.root["Attributes"]["processing_level"])
    # get the data
    Fsd = pfp_utils.GetVariable(ds, "Fsd")
    # save a copy of the unfiltered variable
    var_notMAD = pfp_utils.CopyVariable(var)
    var_notMAD["Label"] = var["Label"] + "_notMAD"
    pfp_utils.CreateVariable(ds, var_notMAD)
    # apply the first stage of the MAD filter
    result = do_madfilter_1(var, Fsd, info, code=24)
    # apply the second stage of the MAD filter
    var = do_madfilter_2(result, info, code=24)
    # get the processing level and description attribute name
    level = str(ds.root["Attributes"]["processing_level"])
    description = "description_" + level
    pfp_utils.append_to_attribute(var["Attr"],{description: "MAD filter applied"})
    mad_attr = [inao["Fsd_threshold"], inao["window_size"], inao["zfc"], inao["edge_threshold"]]
    var["Attr"]["MAD filter"] = ",".join(map(str, mad_attr))
    pfp_utils.CreateVariable(ds, var)
    return

def do_madfilter_1(var, Fsd, info, code=24):
    # get required constants
    inag = info["ApplyMADFilter"]["General"]
    nrecs = inag["nc_nrecs"]
    ts = inag["time_step"]
    nperday = int(24*60/ts)
    # get the MAD filter options
    window_size = info["ApplyMADFilter"]["Options"]["window_size"]
    Fsd_threshold = info["ApplyMADFilter"]["Options"]["Fsd_threshold"]
    zfc = info["ApplyMADFilter"]["Options"]["zfc"]
    # calculate the window size that results in the size of the last window being
    # as close as possible to the size of the other windows
    window_nrecs = window_size * nperday
    n_windows = int(nrecs/window_nrecs)
    n_windows_nrecs = window_nrecs * n_windows
    leftover_nrecs = nrecs - n_windows_nrecs
    addons = int(leftover_nrecs/n_windows)
    # new size for all windows but the last one
    window_nrecs = window_nrecs + addons
    # size of the last window
    last_window_nrecs = window_nrecs + (nrecs - n_windows * window_nrecs)
    # arrays of ones and zeros for general use and an array of MAD flags
    ones = numpy.ones(nrecs, dtype=int)
    zeros = numpy.zeros(nrecs, dtype=int)
    cidx = numpy.zeros(nrecs, dtype=int)
    midx = numpy.where(var["Flag"] != 0)[0]
    # get the day/night indicators based on the Fsd thtreshold.
    # NOTE: qc_auto uses 12 W/m^2 not 20 W/m^2 as stated in Pastorello et al 2020
    # the first and last day time records are included in the night time indicator
    # and vice versa see Papale et al 2006.
    inds = {"day": numpy.ma.where(Fsd["Data"] > Fsd_threshold, ones, zeros),
            "night": numpy.ma.where(Fsd["Data"] <= Fsd_threshold, ones, zeros)}
    inds["day_extended"] = inds["day"] + numpy.roll(inds["day"], 1) + numpy.roll(inds["day"], -1)
    inds["day_extended"] = numpy.where(inds["day_extended"] > 0, ones, zeros)
    inds["night_extended"] = inds["night"] + numpy.roll(inds["night"], 1) + numpy.roll(inds["night"], -1)
    inds["night_extended"] = numpy.where(inds["night_extended"] > 0, ones, zeros)
    # do the business
    # add a dictionary for this z value to the variable
    var[str(zfc)] = {}
    # night time data
    var[str(zfc)]["night"] = {"Data": numpy.ma.masked_where(inds["night_extended"] < 1, var["Data"]),
                              "Flag": numpy.ma.masked_where(inds["night_extended"] < 1, var["Flag"]),
                              "differences": numpy.ma.array(numpy.zeros(nrecs, dtype=float), mask=True),
                              "upr": numpy.zeros(nrecs, dtype=float), "lwr": numpy.zeros(nrecs, dtype=float)}
    # day time data
    var[str(zfc)]["day"] = {"Data": numpy.ma.masked_where(inds["day_extended"] < 1, var["Data"]),
                            "Flag": numpy.ma.masked_where(inds["day_extended"] < 1, var["Flag"]),
                            "differences": numpy.ma.array(numpy.zeros(nrecs, dtype=float), mask=True),
                            "upr": numpy.zeros(nrecs, dtype=float), "lwr": numpy.zeros(nrecs, dtype=float)}
    # combined night and day time daya after MAD filtering with this value of z
    var[str(zfc)]["Data"] = numpy.ma.array(numpy.zeros(nrecs, dtype=float), mask=True)
    var[str(zfc)]["Flag"] = numpy.ma.array(numpy.ones(nrecs, dtype=float), mask=True)
    # loop over day and night times
    for item in ["night", "day"]:
        # local pointer to the dictionary for this z value
        vzi = var[str(zfc)][item]
        # calculate the second differential of the variable
        dm1 = vzi["Data"][1:nrecs-1] - vzi["Data"][0:nrecs-2]
        dp1 = vzi["Data"][2:] - vzi["Data"][1:nrecs-1]
        vzi["differences"][1:nrecs-1] = (dm1 - dp1)
        # loop over the windows, default is 13 days
        for i in range(n_windows):
            si = i * window_nrecs
            ei = si + window_nrecs
            if i == n_windows-1:
                ei = si + last_window_nrecs
            vzi_diff2 = vzi["differences"][si:ei]
            median = numpy.ma.median(vzi_diff2)
            median_abs = numpy.ma.median(numpy.abs(vzi_diff2 - median))
            if numpy.ma.is_masked(median) or numpy.ma.is_masked(median_abs):
                continue
            upr = median + (zfc*median_abs/0.6745)
            lwr = median - (zfc*median_abs/0.6745)
            upr = max([upr, lwr])
            lwr = min([upr, lwr])
            # cidx=2 for observations that fail the MAD test
            fidx = numpy.ma.where((vzi_diff2 > upr) | (vzi_diff2 < lwr))[0]
            cidx[si:ei][fidx] = 2
            # cidx=3 for observations that pass the MAD test
            pidx = numpy.ma.where((vzi_diff2 >= lwr) & (vzi_diff2 <= upr))[0]
            cidx[si:ei][pidx] = 3
            vzi["Data"][si:ei] = numpy.ma.masked_where(((vzi_diff2 > upr) |
                                                        (vzi_diff2 < lwr)),
                                                        var["Data"][si:ei])
            vzi["upr"][si:ei] = upr
            vzi["lwr"][si:ei] = lwr
    # construct the data series for this value of zfc
    idx = numpy.where(inds["day"] == 1)[0]
    var[str(zfc)]["Data"][idx] = var[str(zfc)]["day"]["Data"][idx]
    idx = numpy.where(inds["night"] == 1)[0]
    var[str(zfc)]["Data"][idx] = var[str(zfc)]["night"]["Data"][idx]
    return {"cidx": cidx, "midx": midx, "var": var}

def do_madfilter_2(result, info, code=24):
    # second stage of spike rejection to deal with observations at the start and end of gaps
    inag = info["ApplyMADFilter"]["General"]
    nrecs = inag["nc_nrecs"]
    cidx = result["cidx"]
    midx = result["midx"]
    var = result["var"]
    edge_threshold = info["ApplyMADFilter"]["Options"]["edge_threshold"]
    # get an index of gap edges, these have a cidx value of 0
    eidx = numpy.where(cidx == 0)[0]
    # reject the end values so we can do differences
    idx = numpy.where((eidx > 0) & (eidx < nrecs-1))[0]
    eidx = eidx[idx]
    # indices of points immediately before and after the gap start and end
    emidx = eidx - 1
    epidx = eidx + 1
    # indices of differences at the start of gaps that are greater than the threshold
    mdiff = numpy.ma.abs(var["Data"][eidx] - var["Data"][emidx])
    mdiff_fidx = numpy.ma.where(mdiff > edge_threshold)[0]
    # set cidx=2 to indicate this point fails the second stage check
    cidx[eidx[mdiff_fidx]] = 2
    # indices of differences at the start of gaps that are less than the threshold
    mdiff_pidx = numpy.ma.where(numpy.ma.abs(var["Data"][eidx] - var["Data"][emidx]) <= edge_threshold)[0]
    # set cidx=3 to indicate this point passes the second stage check
    cidx[eidx[mdiff_pidx]] = 3
    # indices of differences at the end of gaps that are greater than the threshold
    pdiff_fidx = numpy.ma.where(numpy.ma.abs(var["Data"][epidx] - var["Data"][eidx]) > edge_threshold)[0]
    # set cidx=2 to indicate this point fails the second stage check
    cidx[eidx[pdiff_fidx]] = 2
    # indices of differences at the end of gaps that are greater than the threshold
    pdiff_pidx = numpy.ma.where(numpy.ma.abs(var["Data"][epidx] - var["Data"][eidx]) <= edge_threshold)[0]
    # set cidx=3 to indicate this point passes the second stage check
    cidx[eidx[pdiff_pidx]] = 3
    # mask data points where cidx!=3, these observations have failed the first or second
    # stage spike check
    var["Data"] = numpy.ma.masked_where(cidx != 3, var["Data"])
    # and set the QC flag for these points
    mad_flags = numpy.full(nrecs, int(code), dtype=int)
    flag = numpy.where(cidx != 3, mad_flags, var["Flag"])
    flag[midx] = var["Flag"][midx]
    var["Flag"] = flag
    # save the conditional index
    var["cidx"] = cidx
    nfail = len(flag[flag==24])
    pfail = int(100*nfail/nrecs+0.5)
    msg = "  MAD filter removed " + str(nfail) + " points (" + str(pfail) + "%) from " + var["Label"]
    if pfail < 10:
        logger.info(msg)
    else:
        logger.warning(msg)
    return var
