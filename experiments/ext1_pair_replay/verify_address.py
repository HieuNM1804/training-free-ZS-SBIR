"""Targeted CPU replay for the address experiments and their fair baselines."""
from . import verify as suite

REPORTS = {
    'role_metricshift', 'role_visualdepth', 'role_apalone', 'role_apmatch',
    'role_headproduct', 'role_jointhead', 'role_latentcls', 'role_coaudit',
    'role_jointrank', 'role_jointgeometry', 'role_addressproof', 'role_reindex',
    'role_posnull', 'role_pairrecover', 'role_bridge', 'role_preference',
    'role_addresspair', 'role_addressclass', 'role_crossindex',
    'role_writebind', 'role_writeoff', 'role_bindingdepth', 'role_inputradius',
    'role_readspread', 'role_entrysignal', 'role_energyclamp',
    'role_displace', 'role_pairvariance', 'role_signaltransfer', 'role_domainswap',
    'role_rivalshift', 'role_rivalorder', 'role_rivalbias', 'role_return',
    'role_contrast', 'role_contrast_bound', 'role_semanticcross',
    'role_span', 'role_unitspan', 'role_moments', 'role_crossmass', 'role_b1inverse',
    'role_b1channel', 'role_b1spectrum', 'role_b1shape', 'role_b1interfere',
    'role_b1atoms', 'role_b1access', 'role_b1paired', 'role_b1trace',
    'role_b1penult', 'role_b1signalbound', 'role_b1auc', 'role_b1risk', 'role_b1duel',
    'role_b1witness', 'role_b1swap', 'role_b1ledger', 'role_b1ledger_b', 'role_b1strong',
    'role_b1coverage', 'role_b1fold', 'role_zwinner', 'role_zbalance',
    'role_zsupport', 'role_zset', 'role_zflow', 'role_ztrace', 'role_zblind', 'role_zminus', 'role_nfactor', 'role_duo', 'role_birth', 'role_clockcause', 'role_nativeplace', 'role_reverseplace', 'role_placebound', 'role_axisbound', 'role_nounstate', 'role_periodnull', 'role_actionpeer', 'role_namecollision', 'role_freshname', 'role_expcontrast', 'role_expfull', 'role_crosshub', 'role_hubcap', 'role_lossfield', 'role_mated', 'role_earlypair', 'role_crosswrite', 'role_pairplace', 'role_patchwrite', 'role_patchtest', 'role_patchcpu', 'role_patchaxis', 'role_patchswap', 'role_patchanchor', 'role_pcp', 'role_colmean', 'role_colmatch', 'role_exwrite', 'role_cycleword', 'role_cyclemass', 'role_sharedcomp', 'role_sharedtop', 'role_omitpanel', 'role_topblind', 'role_onepanel', 'role_blindrel', 'role_blindredraw', 'role_blindlimit', 'role_writepredict', 'role_repeatbudget', 'role_exchangetop', 'role_exchangeconf', 'role_exchangemass', 'role_exchangevote', 'role_orderatt', 'role_exchangeprior', 'role_votecontrol', 'role_idloss', 'role_idpath', 'role_idnorm', 'role_idproj', 'role_idread', 'role_idcost', 'role_idanchor', 'role_idxor', 'role_idpenalty', 'role_leader', 'role_influence', 'role_agree', 'role_witness', 'role_project', 'role_polar', 'role_flip', 'role_directsvd', 'role_affine', 'role_lnshift', 'role_domainbeta', 'role_offset', 'role_outbeta', 'role_shiftmatch', 'role_divisor', 'role_crossbeta', 'role_sameatoms', 'role_meangate', 'role_signmap', 'role_gentropy', 'role_gsplit', 'role_gaparts', 'role_gauge', 'role_codecap', 'role_codeshift', 'role_codecause', 'role_codebook', 'role_codesplits', 'role_codetransfer', 'role_codeperm', 'role_permap', 'role_permgallery', 'role_permfree', 'role_disjoint', 'role_tiecap', 'role_outside', 'role_farname', 'role_recipient', 'role_pairidentity', 'role_pairclass', 'role_pairbound', 'role_pairloo', 'role_ranknull', 'role_swapchoice', 'role_swapmatched', 'role_swapbudget', 'role_sourceidentity', 'role_sourcebenefit', 'role_sourceevents', 'role_tailgroup', 'role_tailpeak', 'role_tailcheck', 'role_tailrank', 'role_tailsize', 'role_tailpaired', 'role_tailmass', 'role_tailaudit', 'role_tailfull', 'role_taildepth', 'role_tailties', 'role_orderlimit', 'role_photopairs', 'role_photocross', 'role_photofield', 'role_tailword', 'role_confselect', 'role_localiso', 'role_readentropy', 'role_entdonor', 'role_readnorm', 'role_entwrite', 'role_entangle', 'role_entfixed', 'role_poolstage', 'role_capcls', 'role_dirgain', 'role_radorder', 'role_radbase', 'role_radside', 'role_radround', 'role_radcause', 'role_visvar', 'role_minstream', 'role_addrutility', 'role_matchaddr', 'role_capbound', 'role_crossquery', 'role_querygap', 'role_swapvis', 'role_seven', 'role_persistnull', 'role_sixpeer', 'role_sixvisual', 'role_sixread', 'role_texthub', 'role_splitnull', 'role_innov', 'role_timeanchor', 'role_crossrate', 'role_crossmlp', 'role_tripcost', 'role_twopath', 'role_newden', 'role_exchangefloor', 'role_renew', 'role_headroom', 'role_gaprun', 'role_jointloss', 'role_poolcross', 'role_poolfactor', 'role_sourcenull', 'role_entsource', 'role_readpath', 'role_termreader', 'role_termshift', 'role_rankmap', 'role_fixedrank', 'role_selecttime', 'role_weakcls', 'role_weaktxt', 'role_photoblock', 'role_photolevel', 'role_posttwo', 'role_secondname', 'role_zcover'
}


def run():
    original = suite.REPORTS
    try:
        suite.REPORTS = {k:v for k,v in original.items() if v in REPORTS}
        assert set(suite.REPORTS.values()) == REPORTS
        suite.verify()
    finally:
        suite.REPORTS = original


if __name__ == '__main__':
    run()
