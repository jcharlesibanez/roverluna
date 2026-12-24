"""CPU checks for portable plans, terrain provenance and preview movement."""

import json
import shutil
import subprocess

import numpy as np
import pytest

from roverluna.planning import ASSETS, SCHEMA, build_site, load_placement, masks, write_editor
from roverluna.terrain import DATA


@pytest.fixture
def plan():
    w, site = build_site("surface", 0, 0.4)
    _, park = masks(w)
    y, x = np.where(park)
    fleet = [dict(x_m=x[k] / 2, y_m=y[k] / 2, count=n) for k, n in [(0, 2), (-1, 4)]]
    return dict(schema=SCHEMA, site=site, carriers=fleet, duration_s=180)


def test_handoff(plan, tmp_path):
    path = tmp_path / "survey.json"
    path.write_text(json.dumps(plan))
    w, pose, count, site, seconds = load_placement(path, 2)
    c = plan["carriers"][1]
    assert (w.size, count, site["seed"], seconds) == (64, 4, 0, 180)
    np.testing.assert_equal(pose, [c["x_m"], c["y_m"], 0])
    with pytest.raises(ValueError, match="outside"):
        load_placement(path, 3)


@pytest.mark.parametrize("bad", ["fingerprint", "overlap", "range", "edge", "count"])
def test_invalid_plan(plan, tmp_path, bad):
    a, b = plan["carriers"]
    if bad == "fingerprint":
        plan["site"]["height_sha256"] = "wrong"
    if bad == "overlap":
        b.update(a)
    if bad == "range":
        b["y_m"] = 64
    if bad == "edge":
        b["x_m"] = 0
    if bad == "count":
        b["count"] = True
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError):
        load_placement(path)


def test_offline_editor(tmp_path):
    path = tmp_path / "planner.html"
    write_editor(path, "surface", 1, 0.4)
    html = path.read_text()
    assert "{{" not in html and "<script src" not in html and "class Survey" in html
    assert "height_sha256" in html


@pytest.mark.skipif(not (DATA / "lola" / "Site01.tif").exists(), reason="LOLA not cached")
def test_geographic_center():
    w, site = build_site("lola", 0, 0.4, [-89.35658, -123.72468])
    assert w.name == "Site01-554-1833"
    assert site["source_resolution_m"] == 5
    with pytest.raises(ValueError, match="outside"):
        build_site("lola", 0, 0.4, [-45, 0])


@pytest.mark.skipif(not shutil.which("node"), reason="Node needed for browser algorithm checks")
def test_exploration():
    script = (ASSETS / "explore.js").read_text() + """
const assert = require('node:assert/strict');
const drive = new Uint8Array(cells);
for(let i=0;i<cells;i++) {
  drive[i]=X(i)>2 && X(i)<125 && Y(i)>2 && Y(i)<125 && X(i)!==64;
}
function run() {
  const m=new Survey(drive,[{i:cell(14,30),count:4},{i:cell(47,36),count:3}]);
  for(let t=0;t<180;t++) m.tick();
  assert.equal(m.area,m.owner.filter(Boolean).length/4);
  assert(m.area>800 && m.area<=4096);
  for(const s of m.scouts) {
    assert.equal(s.track.length,181-s.release);
    assert(s.meters>10);
    s.track.forEach((j,t)=>{
      assert(m.drive[j]);
      assert.equal(X(j)>64, s.team===1);
      if(t) assert(distance(j,s.track[t-1])<=1);
    });
  }
  return m.scouts;
}
assert.deepEqual(run(),run());
const survey=new Survey(drive,[{i:cell(14,30),count:1}],(x,y)=>.1*x);
survey.tick();assert.equal(survey.observations.length,0);
survey.tick();assert.equal(survey.observations[0].label,"Hillside");
assert.equal(survey.observations[0].slope_deg,11.3);
for(let i=0;i<10;i++)survey.tick();
assert.equal(survey.observations.length,1);
"""
    subprocess.run(["node", "-e", script], check=True)


def test_fractional_minutes_preserve_complete_control_steps():
    from types import SimpleNamespace

    from roverluna.mission import run

    ticks = []
    m = SimpleNamespace(sim=SimpleNamespace(control_dt=0.2), step=lambda: ticks.append(1), summary=lambda: len(ticks))
    assert run(m, 0.36 * 60) == 108
    assert run(m, 0.19) == 108  # No partial steps.


@pytest.mark.skipif(not shutil.which("node"), reason="Node needed for planner controls")
def test_study_controls_and_results():
    editor = (ASSETS / "editor.js").read_text()
    script = """
const assert=require('node:assert/strict');
const controls={}, $=key=>controls[key]??={};
const output=[];
const document={createElement:()=>({})};
$('outcomes').replaceChildren=()=>{};
$('outcomes').append=node=>output.push(node.textContent);
$('outcomes').scrollIntoView=()=>{};
""" + editor[editor.index("let importedOptions"):editor.index("function planData")] + """
$('duration').value='180';
restoreStudy({trials:4,requirements:{recovered_pct:8,reserve_pct:17,max_losses:0,return_home:true},
designs:[{name:'Shared',strategy:'shared',radio_m:22,recall_s:60},{name:'Resilient',strategy:'resilient',radio_m:22,recall_s:60}]});
assert.equal(importedOptions,null);
const study=studyOptions();
assert.equal(study.trials,4);
assert.deepEqual(study.requirements,{recovered_pct:8,reserve_pct:17,max_losses:0,return_home:true});
assert.equal(study.designs[1].strategy,'resilient');
assert.equal(study.designs[0].radio_m,22);
assert.equal(study.designs[0].recall_s,60);
restoreStudy({schema:'roverluna.study.v1',plan:{},trials:2,designs:[{battery_wh:55}]});
assert.deepEqual(studyOptions(),{trials:2,designs:[{battery_wh:55}]});
openResults({study:{plan:{}},comparison:[{name:'test',successes:2,trials:4,median:{recovered_pct:12.3,reserve_pct:50},any_loss_pct:25}]},false);
assert.match(output[1],/2\\/4 passed/);
assert.match(output[1],/12.3% recovered/);
"""
    subprocess.run(["node", "-e", script], check=True)
