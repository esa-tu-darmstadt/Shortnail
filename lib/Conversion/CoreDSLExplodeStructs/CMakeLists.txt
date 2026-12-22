add_shortnail_library(ShortnailCoreDSLExplodeStructs
    CoreDSLExplodeStructRegisters.cpp
    CoreDSLExplodeStructValues.cpp
    StructUtils.cpp

    DEPENDS
    MLIRConversionPassIncGen

    LINK_LIBS PUBLIC
    MLIRArithDialect
    MLIRControlFlowDialect
    MLIRControlFlowTransforms
    MLIRFuncDialect
    MLIRIR
    MLIRPass
    MLIRSCFDialect
    MLIRTransformUtils

    CIRCTHW
    CIRCTHWArith

    ShortnailCoreDSL
)
