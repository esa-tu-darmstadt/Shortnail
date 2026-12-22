// RUN: shortnail-opt %s -coredsl-explode-struct-values | FileCheck %s --check-prefixes=CHECK,VALUES
// RUN: shortnail-opt %s -coredsl-explode-struct-registers -coredsl-explode-struct-values | FileCheck %s --check-prefixes=CHECK,BOTH --implicit-check-not=hw.struct

// CHECK-LABEL: coredsl.isax "Registers"
coredsl.isax "Registers" {
  coredsl.register local @R : !hw.struct<x: ui32, y: si8>

  // CHECK-LABEL: func.func @access(
  // CHECK-SAME: %[[C:.*]]: i1, %[[X:.*]]: ui32, %[[Y:.*]]: si8)
  func.func @access(%c : i1, %s : !hw.struct<x: ui32, y: si8>) {
    // Without exploding the registers, structs remain only at the accesses
    // VALUES-NEXT: %[[S:.*]] = coredsl.get @R : !hw.struct<x: ui32, y: si8>
    // VALUES-DAG: %[[SX:.*]] = hw.struct_extract %[[S]]["x"] : !hw.struct<x: ui32, y: si8>
    // VALUES-DAG: %[[SY:.*]] = hw.struct_extract %[[S]]["y"] : !hw.struct<x: ui32, y: si8>
    // BOTH-NEXT: %[[SX:.*]] = coredsl.get @EXPLODED0_R_x : ui32
    // BOTH-NEXT: %[[SY:.*]] = coredsl.get @EXPLODED1_R_y : si8
    // CHECK: %[[NX:.*]] = arith.select %[[C]], %[[SX]], %[[X]] : ui32
    // CHECK-NEXT: %[[NY:.*]] = arith.select %[[C]], %[[SY]], %[[Y]] : si8
    // VALUES-NEXT: %[[N:.*]] = hw.struct_create (%[[NX]], %[[NY]]) : !hw.struct<x: ui32, y: si8>
    // VALUES-NEXT: coredsl.set @R = %[[N]] : !hw.struct<x: ui32, y: si8>
    // BOTH-NEXT: coredsl.set @EXPLODED0_R_x = %[[NX]] : ui32
    // BOTH-NEXT: coredsl.set @EXPLODED1_R_y = %[[NY]] : si8
    // CHECK-NEXT: return
    %0 = coredsl.get @R : !hw.struct<x: ui32, y: si8>
    %1 = arith.select %c, %0, %s : !hw.struct<x: ui32, y: si8>
    coredsl.set @R = %1 : !hw.struct<x: ui32, y: si8>
    return
  }
}
