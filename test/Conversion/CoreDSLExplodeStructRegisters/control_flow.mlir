// RUN: shortnail-opt %s -coredsl-explode-struct-registers | shortnail-opt | FileCheck %s

// CHECK-LABEL: coredsl.isax "ControlFlow"
coredsl.isax "ControlFlow" {
  coredsl.register local @R : !hw.struct<x: ui32, y: ui32>
  coredsl.register local @S : !hw.struct<x: ui32, y: ui32>

  // CHECK-LABEL: coredsl.instruction @MultipleResults
  coredsl.instruction @MultipleResults("0000000", %rs1 : ui5, "00000000000000000000") {
    %bit = coredsl.cast %rs1 : ui5 to ui1
    %c = coredsl.cast %bit : ui1 to i1
    // CHECK: %[[R:.*]] = hw.struct_create
    // CHECK: %[[S:.*]] = hw.struct_create
    %r = coredsl.get @R : !hw.struct<x: ui32, y: ui32>
    %s = coredsl.get @S : !hw.struct<x: ui32, y: ui32>
    // CHECK: %[[IF:.*]]:2 = scf.if
    // CHECK: scf.yield %[[R]], %[[S]]
    // CHECK: scf.yield %[[S]], %[[R]]
    %if:2 = scf.if %c -> (!hw.struct<x: ui32, y: ui32>, !hw.struct<x: ui32, y: ui32>) {
      scf.yield %r, %s : !hw.struct<x: ui32, y: ui32>, !hw.struct<x: ui32, y: ui32>
    } else {
      scf.yield %s, %r : !hw.struct<x: ui32, y: ui32>, !hw.struct<x: ui32, y: ui32>
    }
    // CHECK: hw.struct_extract %[[IF]]#1["x"]
    // CHECK: hw.struct_extract %[[IF]]#1["y"]
    coredsl.set @R = %if#1 : !hw.struct<x: ui32, y: ui32>
    coredsl.end
  }

  // CHECK-LABEL: coredsl.instruction @Spawn
  coredsl.instruction @Spawn("0000000", %rs1 : ui5, "00000000000000000000") {
    %r = coredsl.get @R : !hw.struct<x: ui32, y: ui32>
    // CHECK: coredsl.spawn
    // CHECK: coredsl.set @EXPLODED2_S_x =
    // CHECK: coredsl.set @EXPLODED3_S_y =
    coredsl.spawn {
      coredsl.set @S = %r : !hw.struct<x: ui32, y: ui32>
      coredsl.end
    }
  }

  // CHECK-LABEL: func.func @unreachableBlock
  func.func @unreachableBlock(%v : !hw.struct<x: ui32, y: ui32>) {
    return
  ^dead:
    // CHECK: coredsl.set @EXPLODED0_R_x =
    // CHECK: coredsl.set @EXPLODED1_R_y =
    coredsl.set @R = %v : !hw.struct<x: ui32, y: ui32>
    return
  }
}
