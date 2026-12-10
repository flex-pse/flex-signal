API reference
=============

The public API. Everything a typical user needs is importable from the top-level
package: ``import flexsignal as fs``, then ``fs.Pipeline``, ``fs.run``,
``fs.clean.Hampel`` and so on.

Lower layers never import higher ones, only the flex-pse integration touches
flex-pse, and nothing imports Acquirium (flex-orchestrator handles Acquirium
data). ``lint-imports`` enforces these rules.

.. toctree::
   :maxdepth: 1

   pipeline
   steps
   eval
   handoff
   viz
   spec
   core
   io_backends
   testing
   integrations
