// RUN: shortnail-opt %s -coredsl-explode-struct-registers | shortnail-opt | FileCheck %s

// Discardable attributes are kept on all state elements and accesses
// CHECK-LABEL: coredsl.isax "Attributes"
coredsl.isax "Attributes" {
  // CHECK: coredsl.register local @EXPLODED0_R_x[4]  : ui32 {foo.reg = 1 : i32}
  // CHECK: coredsl.register local @EXPLODED1_R_y[4]  : ui8 {foo.reg = 1 : i32}
  coredsl.register local @R[4] : !hw.struct<x: ui32, y: ui8> {foo.reg = 1 : i32}
  // CHECK: coredsl.alias @EXPLODED2_A_x = @EXPLODED0_R_x[1:0] {foo.alias}
  // CHECK: coredsl.alias @EXPLODED3_A_y = @EXPLODED1_R_y[1:0] {foo.alias}
  coredsl.alias @A = @R[1:0] {foo.alias}

  // CHECK-LABEL: func.func @accesses
  func.func @accesses(%i : ui2) {
    // CHECK: coredsl.get @EXPLODED0_R_x[%{{.*}} : ui2] : ui32 {foo.get}
    // CHECK: coredsl.get @EXPLODED1_R_y[%{{.*}} : ui2] : ui8 {foo.get}
    %0 = coredsl.get @R[%i : ui2] : !hw.struct<x: ui32, y: ui8> {foo.get}
    // CHECK: coredsl.set @EXPLODED0_R_x[%{{.*}} : ui2] = %{{.*}} : ui32 {foo.set}
    // CHECK: coredsl.set @EXPLODED1_R_y[%{{.*}} : ui2] = %{{.*}} : ui8 {foo.set}
    coredsl.set @R[%i : ui2] = %0 : !hw.struct<x: ui32, y: ui8> {foo.set}
    // CHECK-COUNT-4: coredsl.get {{.*}} {foo.range_get}
    %1 = coredsl.get @R[1:0] : ui80 {foo.range_get}
    // CHECK-COUNT-4: coredsl.set {{.*}} {foo.range_set}
    coredsl.set @R[1:0] = %1 : ui80 {foo.range_set}
    return
  }
}
