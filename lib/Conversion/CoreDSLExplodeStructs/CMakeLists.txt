add_shortnail_library(ShortnailCoreDSLExplodeStructs
    CoreDSLExplodeStructRegisters.cpp
    StructUtils.cpp

    DEPENDS
    MLIRConversionPassIncGen

    LINK_LIBS PUBLIC
    MLIRIR
    MLIRPass

    CIRCTHW

    ShortnailCoreDSL
)
