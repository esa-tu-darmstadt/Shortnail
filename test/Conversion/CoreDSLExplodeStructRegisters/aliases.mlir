// RUN: shortnail-opt %s -coredsl-explode-struct-registers | shortnail-opt | FileCheck %s

// Aliases of struct registers are exploded alongside the registers
// CHECK-LABEL: coredsl.isax "Aliases"
coredsl.isax "Aliases" {
  // An alias may be declared before its register
  // CHECK: coredsl.alias @EXPLODED2_RANGE_x = @EXPLODED0_REGS_x[5:2]
  // CHECK: coredsl.alias @EXPLODED3_RANGE_n_y = @EXPLODED1_REGS_n_y[5:2]
  coredsl.alias @RANGE = @REGS[5:2]
  // CHECK: coredsl.register local @EXPLODED0_REGS_x[8]  : ui32
  // CHECK: coredsl.register local @EXPLODED1_REGS_n_y[8]  : si16
  coredsl.register local @REGS[8] : !hw.struct<x: ui32, n: !hw.struct<y: si16>>
  // CHECK: coredsl.alias const @EXPLODED4_SINGLE_x = @EXPLODED0_REGS_x[7]
  // CHECK: coredsl.alias const @EXPLODED5_SINGLE_n_y = @EXPLODED1_REGS_n_y[7]
  coredsl.alias const @SINGLE = @REGS[7]

  // Aliases of scalar registers are not modified
  // CHECK: coredsl.register local @SCALARS[8]  : ui32
  coredsl.register local @SCALARS[8] : ui32
  // CHECK: coredsl.alias @SCALAR_ALIAS = @SCALARS[3:0]
  coredsl.alias @SCALAR_ALIAS = @SCALARS[3:0]

  // CHECK-LABEL: func.func @accesses
  // CHECK-SAME: %[[I:[^:]*]]: ui2
  func.func @accesses(%i : ui2) {
    // CHECK: %[[X:.*]] = coredsl.get @EXPLODED4_SINGLE_x : ui32
    // CHECK: %[[Y:.*]] = coredsl.get @EXPLODED5_SINGLE_n_y : si16
    // CHECK: %[[N:.*]] = hw.struct_create (%[[Y]]) : !hw.struct<y: si16>
    // CHECK: hw.struct_create (%[[X]], %[[N]])
    %0 = coredsl.get @SINGLE : !hw.struct<x: ui32, n: !hw.struct<y: si16>>
    // CHECK: coredsl.set @EXPLODED2_RANGE_x[%[[I]] : ui2] =
    // CHECK: coredsl.set @EXPLODED3_RANGE_n_y[%[[I]] : ui2] =
    coredsl.set @RANGE[%i : ui2] = %0 : !hw.struct<x: ui32, n: !hw.struct<y: si16>>
    // CHECK: coredsl.get @EXPLODED2_RANGE_x[1] : ui32
    // CHECK: coredsl.get @EXPLODED3_RANGE_n_y[1] : si16
    // CHECK: coredsl.get @EXPLODED2_RANGE_x[0] : ui32
    // CHECK: coredsl.get @EXPLODED3_RANGE_n_y[0] : si16
    %1 = coredsl.get @RANGE[1:0] : ui96
    return
  }
}
