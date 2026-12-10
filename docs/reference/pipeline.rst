Pipelines and entry points
==========================

Running a spec
--------------

These are the entry points flex-orchestrator will wrap: a
spec goes in and a JSON-able result comes out, with no file I/O when data is
passed in.

.. currentmodule:: flexsignal

.. autofunction:: run

.. autofunction:: fit

.. autoclass:: RunResult
   :members:

Pipelines
---------

.. autoclass:: Pipeline
   :members: add_step, from_spec, fit, run_on, plot_steps

.. autoclass:: FittedPipeline
   :members: apply_to, trace, plot_steps, report, to_payload, from_payload, save, load

.. currentmodule:: flexsignal.pipeline

.. autofunction:: bind_inputs

.. autofunction:: step_record
