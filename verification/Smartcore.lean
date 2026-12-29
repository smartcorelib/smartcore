module

import Lean
public import Smartcore.Arrays
public import Smartcore.Indexing
public import Smartcore.Matmul
public import Smartcore.Gram
public import Smartcore.Summary

-- Audit all public Smartcore theorems, including transitive dependencies.
open Lean in
run_cmd do
  let env ← getEnv
  for (name, info) in env.constants do
    if (`Smartcore).isPrefixOf name && info.isTheorem then
      for ax in ← collectAxioms name do
        unless #[`propext, `Classical.choice, `Quot.sound].contains ax do
          throwError "Unexpected axiom {ax} in {name}"
