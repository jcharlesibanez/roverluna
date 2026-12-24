"""Discoverable JSON Schema for composing studies. Preflight enforces cross-field rules."""

from dataclasses import asdict

from .bodies import PRESET_NAMES, SCHEMA as BODY_SCHEMA
from .design import DESIGN_LIMITS, Design, Requirements
from .experiments import BATCH, Budget, reply
from .fleet import SIZES
from .study import STUDY
from .terrain import KINDS


def obj(properties, required=()):
    return dict(type="object", properties=properties, required=list(required), additionalProperties=False)


def bounded(low, high, kind="number"):
    return dict(type=kind, minimum=low, maximum=high)


def interval(low, high, default):
    scalar = bounded(low, high)
    return dict(oneOf=[scalar, dict(type="array", minItems=2, maxItems=2, items=scalar)], default=default)


def describe(budget=None):
    design = dict(name=dict(type="string", minLength=1, maxLength=80),
                  roverlings=dict(enum=[None, 1, 2, 3, 4]), strategy=dict(enum=["shared", "independent", "resilient"]))
    design.update({key: bounded(low, high) for key, low, high in DESIGN_LIMITS})
    for key, value in asdict(Design()).items():
        design[key]["default"] = value
    target = dict(x_m=bounded(0, 128), y_m=bounded(0, 128), layer=dict(enum=["outside", "cave"]),
                  radius_m=bounded(0.25, 180), min_pct=bounded(0, 100))
    requirements = {k: bounded(0, 100) for k in ("recovered_pct", "verified_pct", "cave_pct", "reserve_pct")}
    requirements.update(max_losses=bounded(0, 16, "integer"), return_home=dict(type="boolean"),
                        science=dict(oneOf=[obj(target, target), dict(type="null")]))
    for key, value in asdict(Requirements()).items():
        requirements[key]["default"] = value
    failure = dict(carrier=bounded(1, 4, "integer"), scout=bounded(1, 4, "integer"), at_s=bounded(0, 86399, "integer"))
    axes = {k: dict(type="array", items=v, minItems=1) for k, v in design.items() if k != "name"}
    body_spec = dict(
        oneOf=[
            dict(type="string", description=f"Preset ({', '.join(PRESET_NAMES)}) or path to a {BODY_SCHEMA} JSON file."),
            dict(type="object", description=f"Inline {BODY_SCHEMA} celestial body object (supports 'extends')."),
        ],
        default="moon",
    )
    study = obj(dict(
        schema=dict(const=STUDY), seed=dict(bounded(0, 2**31 - 500000, "integer"), default=17),
        body=body_spec,
        trials=dict(bounded(1, 10000, "integer"), default=1), terrain=dict(enum=list(KINDS), default="surface"),
        size=dict(enum=list(SIZES), default=64), seconds=dict(bounded(1, 86400, "integer"), default=180),
        difficulty=interval(0, 1, 0.4), charge=interval(0, 1, 1), sun_elevation=interval(-90, 90, 12),
        soil_spread=dict(bounded(0, 0.9), default=0), requirements=obj(requirements),
        failure=dict(oneOf=[obj(failure, failure), dict(type="null")]),
        plan=dict(type="object", description="Exported surface plan. Omit terrain, size, seconds and difficulty."),
        designs=dict(type="array", minItems=1, items=obj(design)),
        sweep=dict(obj(axes), minProperties=1, description="Cartesian product over one base design, up to 256 variants.")
    ), ["schema"])
    ref = {"$ref": "#/$defs/study"}
    batch = obj(dict(schema=dict(const=BATCH), studies=dict(type="array", minItems=1, items=ref)), ["schema", "studies"])
    schema = {"$schema": "https://json-schema.org/draft/2020-12/schema", "$defs": {"study": study}, "oneOf": [ref, batch]}
    return reply("schema", input_schema=schema, budget=asdict(budget or Budget()),
                 example=dict(schema=STUDY, size=32, seconds=40, seed=5, designs=[dict(roverlings=1)],
                              sweep=dict(radio_m=[60, 0])),
                 notes="Validate before execution. The first design is the baseline. Trials share conditions across designs. "
                       "A completed simulation may miss mission requirements. Read comparison and misses.")
