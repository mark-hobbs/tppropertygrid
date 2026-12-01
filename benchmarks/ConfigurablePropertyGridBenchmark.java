package tppropertygrid.benchmark;

import com.equinor.neqsim.benchmark.longrun.PropertyTableBenchmark;
import org.openjdk.jmh.annotations.Benchmark;
import org.openjdk.jmh.annotations.Param;
import org.openjdk.jmh.annotations.Scope;
import org.openjdk.jmh.annotations.State;

/** JMH entry point for grid dimensions other than the upstream benchmark's default. */
@State(Scope.Thread)
public class ConfigurablePropertyGridBenchmark {
  @Param({"150"})
  public int pressures;

  @Param({"150"})
  public int temperatures;

  @Benchmark
  public double propertyGrid() {
    return PropertyTableBenchmark.propertyGrid(pressures, temperatures);
  }
}
