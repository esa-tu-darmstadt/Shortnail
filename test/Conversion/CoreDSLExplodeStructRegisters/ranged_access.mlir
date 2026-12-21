// RUN: shortnail-opt %s -coredsl-explode-struct-registers | shortnail-opt | FileCheck %s

// Ranged accesses use the concatenated bits of all structs. The element at the
// `from` offset, and the first member of each struct, are in the MSBs.
// CHECK-LABEL: coredsl.isax "RangedAccess"
coredsl.isax "RangedAccess" {
  coredsl.register local @R[5] : !hw.struct<x: ui32, n: !hw.struct<y: si8>>

  // CHECK-LABEL: func.func @getDescending
  func.func @getDescending() -> ui80 {
    // CHECK-NEXT: %[[X4:.*]] = coredsl.get @EXPLODED0_R_x[4] : ui32
    // CHECK-NEXT: %[[Y4:.*]] = coredsl.get @EXPLODED1_R_n_y[4] : si8
    // CHECK-NEXT: %[[X3:.*]] = coredsl.get @EXPLODED0_R_x[3] : ui32
    // CHECK-NEXT: %[[Y3:.*]] = coredsl.get @EXPLODED1_R_n_y[3] : si8
    // CHECK-NEXT: %[[C0:.*]] = coredsl.concat %[[X4]], %[[Y4]] : ui32, si8
    // CHECK-NEXT: %[[C1:.*]] = coredsl.concat %[[C0]], %[[X3]] : ui40, ui32
    // CHECK-NEXT: %[[C2:.*]] = coredsl.concat %[[C1]], %[[Y3]] : ui72, si8
    // CHECK-NEXT: return %[[C2]] : ui80
    %0 = coredsl.get @R[4:3] : ui80
    return %0 : ui80
  }

  // CHECK-LABEL: func.func @getAscending
  func.func @getAscending() -> ui80 {
    // CHECK-NEXT: %[[X3:.*]] = coredsl.get @EXPLODED0_R_x[3] : ui32
    // CHECK-NEXT: %[[Y3:.*]] = coredsl.get @EXPLODED1_R_n_y[3] : si8
    // CHECK-NEXT: %[[X4:.*]] = coredsl.get @EXPLODED0_R_x[4] : ui32
    // CHECK-NEXT: %[[Y4:.*]] = coredsl.get @EXPLODED1_R_n_y[4] : si8
    // CHECK-NEXT: %[[C0:.*]] = coredsl.concat %[[X3]], %[[Y3]] : ui32, si8
    // CHECK-NEXT: %[[C1:.*]] = coredsl.concat %[[C0]], %[[X4]] : ui40, ui32
    // CHECK-NEXT: %[[C2:.*]] = coredsl.concat %[[C1]], %[[Y4]] : ui72, si8
    // CHECK-NEXT: return %[[C2]] : ui80
    %0 = coredsl.get @R[3:4] : ui80
    return %0 : ui80
  }

  // CHECK-LABEL: func.func @setDescending
  // CHECK-SAME: %[[V:[^:]*]]: ui80
  func.func @setDescending(%v : ui80) {
    // CHECK-NEXT: %[[X1:.*]] = coredsl.bitextract %[[V]][79:48] : (ui80) -> ui32
    // CHECK-NEXT: coredsl.set @EXPLODED0_R_x[1] = %[[X1]] : ui32
    // CHECK-NEXT: %[[U1:.*]] = coredsl.bitextract %[[V]][47:40] : (ui80) -> ui8
    // CHECK-NEXT: %[[Y1:.*]] = coredsl.cast %[[U1]] : ui8 to si8
    // CHECK-NEXT: coredsl.set @EXPLODED1_R_n_y[1] = %[[Y1]] : si8
    // CHECK-NEXT: %[[X0:.*]] = coredsl.bitextract %[[V]][39:8] : (ui80) -> ui32
    // CHECK-NEXT: coredsl.set @EXPLODED0_R_x[0] = %[[X0]] : ui32
    // CHECK-NEXT: %[[U0:.*]] = coredsl.bitextract %[[V]][7:0] : (ui80) -> ui8
    // CHECK-NEXT: %[[Y0:.*]] = coredsl.cast %[[U0]] : ui8 to si8
    // CHECK-NEXT: coredsl.set @EXPLODED1_R_n_y[0] = %[[Y0]] : si8
    // CHECK-NEXT: return
    coredsl.set @R[1:0] = %v : ui80
    return
  }

  // CHECK-LABEL: func.func @setAscending
  // CHECK-SAME: %[[V:[^:]*]]: ui80
  func.func @setAscending(%v : ui80) {
    // CHECK: %[[X0:.*]] = coredsl.bitextract %[[V]][79:48] : (ui80) -> ui32
    // CHECK-NEXT: coredsl.set @EXPLODED0_R_x[0] = %[[X0]] : ui32
    // CHECK: %[[X1:.*]] = coredsl.bitextract %[[V]][39:8] : (ui80) -> ui32
    // CHECK-NEXT: coredsl.set @EXPLODED0_R_x[1] = %[[X1]] : ui32
    coredsl.set @R[0:1] = %v : ui80
    return
  }

  // The base index is kept, also in combination with negative offsets
  // CHECK-LABEL: func.func @baseIndex
  // CHECK-SAME: %[[I:[^:]*]]: ui2
  func.func @baseIndex(%i : ui2) {
    // CHECK: coredsl.get @EXPLODED0_R_x[%[[I]] : ui2, 1] : ui32
    // CHECK: coredsl.get @EXPLODED0_R_x[%[[I]] : ui2, 0] : ui32
    // CHECK: coredsl.get @EXPLODED0_R_x[%[[I]] : ui2, -1] : ui32
    %0 = coredsl.get @R[%i : ui2, 1:-1] : ui120
    // CHECK: coredsl.set @EXPLODED0_R_x[%[[I]] : ui2, -2] =
    // CHECK: coredsl.set @EXPLODED0_R_x[%[[I]] : ui2, -1] =
    // CHECK: coredsl.set @EXPLODED0_R_x[%[[I]] : ui2, 0] =
    coredsl.set @R[%i : ui2, -2:0] = %0 : ui120
    return
  }
}
