"""Adapters to the rest of the ecosystem, each behind its own optional extra.

Each subpackage imports its target library only inside itself. Acquirium is
not one of them: flex-orchestrator reads and stores Acquirium data and passes
flex-signal pandas data or SignalFrames.
"""
