/*
  evo.h - environment-overridable search/eval constants for evolution pilot.
  Every parameter defaults to the exact Stockfish 19 constant.
  Override with env var SF_EVO_<NAME> (decimal integer), e.g. SF_EVO_LMR_BASE=950.
*/
#ifndef EVO_H_INCLUDED
#define EVO_H_INCLUDED

namespace Stockfish::Evo {

#define EVO_PARAMS(X) \
    X(LMR_GAMUT, 1024) \
    X(LMR_DIV, 577) \
    X(LMR_QI, 197) \
    X(LMR_BASE, 982) \
    X(LMR_TTPV_ADD, 929) \
    X(LMR_TTPV_SUB, 3023) \
    X(LMR_TTPV_PV, 1004) \
    X(LMR_TTPV_VAL, 885) \
    X(LMR_TTPV_DEPTH, 816) \
    X(LMR_TTPV_CUT, 940) \
    X(LMR_OFFSET, 697) \
    X(LMR_MC, 65) \
    X(LMR_CUT, 4026) \
    X(LMR_CUT_NOTT, 933) \
    X(LMR_TTCAP, 1079) \
    X(LMR_TT_MOVE, 2179) \
    X(LMR_STAT, 439) \
    X(LMR_ALL, 276) \
    X(LMR_REDUCE1, 5234) \
    X(LMR_REDUCE2, 5487) \
    X(LMP_BASE, 3) \
    X(LMP_DENOM, 2) \
    X(RAZOR, 482) \
    X(FUT_CHILD_BASE, 45) \
    X(FUT_CHILD_SLOPE, 4) \
    X(FUT_CHILD_CAP, 85) \
    X(FUT_CHILD_NOTT, 20) \
    X(FUT_CHILD_IMP, 2789) \
    X(FUT_CHILD_WORS, 335) \
    X(FUT_CAPT_BASE, 234) \
    X(FUT_CAPT_DEPTH, 247) \
    X(FUT_CAPT_CHIST, 134) \
    X(SEE_CAPT_DEPTH, 177) \
    X(SEE_CAPT_CHIST, 34) \
    X(FUT_PARENT_LINEAR, 119) \
    X(FUT_PARENT_ALPHA, 90) \
    X(FUT_PARENT_BASE, 164) \
    X(FUT_PARENT_LIMIT, 12) \
    X(SEE_QUIET, 23) \
    X(CONT_PRUNE, 4136) \
    X(MAIN_HIST_PRUNE, 69) \
    X(NMP_R, 7) \
    X(NMP_R_DEPTH, 3) \
    X(NMP_EVAL_DEPTH, 13) \
    X(NMP_IMP, 47) \
    X(NMP_BETA, 365) \
    X(PROBCUT_BETA, 241) \
    X(PROBCUT_IMP, 64) \
    X(PROBCUT_SMALL, 428) \
    X(SINGULAR_DEPTH, 6) \
    X(SINGULAR_MARGIN, 59) \
    X(SINGULAR_TTPV, 66) \
    X(SINGULAR_EXT_NEG, 3) \
    X(ASP_BASE, 5) \
    X(ASP_MSS, 10193) \
    X(ASP_GROW, 47) \
    X(OPTIMISM, 114) \
    X(OPTIMISM_DEN, 85) \
    X(IIR_DEPTH, 6) \
    X(QS_FUT_BASE, 306) \
    X(QS_FUT_MOVES, 2) \
    X(QS_SEE, 74) \
    X(HIST_AGE_NUM, 729) \
    X(MOVE_CAPT_HIST, 7) \
    X(MOVE_QUIET_WEIGHT, 2) \
    X(MOVE_GOOD_CAPT_SEE, 18) \
    X(MOVE_TT_QUIET_MIN, 3560) \
    X(MOVE_GOOD_QUIET, -14000) \
    X(EVAL_OPTIMISM, 476) \
    X(EVAL_COMPLEXITY, 18236) \
    X(EVAL_MATERIAL, 534) \
    X(EVAL_OPT_BLEND, 7675) \
    X(EVAL_BLEND_DEN, 91000) \
    X(EVAL_R50, 199)

#define EVO_DECL(name, def) extern int name;
EVO_PARAMS(EVO_DECL)
#undef EVO_DECL

}  // namespace Stockfish::Evo

#endif
