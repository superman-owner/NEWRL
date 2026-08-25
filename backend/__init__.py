"""Production-oriented HTTP backend for Project Apeiron.

Import ``backend.main`` explicitly when the ASGI app is needed. Keeping this
package initializer side-effect free avoids starting job executors during
configuration and tooling imports.
"""
