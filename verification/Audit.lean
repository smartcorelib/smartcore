-- Keep this file outside the Lean module system. The audit needs the
-- proof bodies of imported theorems, including their private dependencies.
import Lean
import Smartcore

open Lean in
run_cmd do
  let env ← getEnv
  let mut counts : NameMap Nat := {}
  for (name, info) in env.constants do
    unless info.isTheorem do continue
    let some idx := env.getModuleIdxFor? name | continue
    let source := env.header.moduleNames[idx.toNat]!
    if (`Smartcore).isPrefixOf source || (`Smartcore).isPrefixOf name then
      counts := counts.insert source (counts.getD source 0 + 1)
      for ax in ← collectAxioms name do
        unless #[`propext, `Classical.choice, `Quot.sound].contains ax do
          throwError "Unexpected axiom {ax} in {name}"
  if counts.isEmpty then
    throwError "No Smartcore theorems audited"
  for (source, count) in counts do
    logInfo m!"Audited {source}: {count} theorems"
