"""Explicit registration of the two historical Oracle metrics (3m threshold)."""
from habitat.core.registry import registry
from habitat.core.embodied_task import Measure
from habitat.tasks.nav.nav import DistanceToGoal
@registry.register_measure
class OracleSuccess(Measure):
 cls_uuid='oracle_success'
 def _get_uuid(self,*args,**kwargs):return self.cls_uuid
 def reset_metric(self,*args,task,**kwargs):
  task.measurements.check_measure_dependencies(self.uuid,[DistanceToGoal.cls_uuid]);self._metric=0.;self.update_metric(task=task)
 def update_metric(self,*args,task,**kwargs):self._metric=float(self._metric or task.measurements.measures[DistanceToGoal.cls_uuid].get_metric()<3.)
@registry.register_measure
class OracleNavigationError(Measure):
 cls_uuid='oracle_navigation_error'
 def _get_uuid(self,*args,**kwargs):return self.cls_uuid
 def reset_metric(self,*args,task,**kwargs):
  task.measurements.check_measure_dependencies(self.uuid,[DistanceToGoal.cls_uuid]);self._metric=float('inf');self.update_metric(task=task)
 def update_metric(self,*args,task,**kwargs):self._metric=min(self._metric,task.measurements.measures[DistanceToGoal.cls_uuid].get_metric())
