import com.equinor.neqsim.benchmark.longrun.PropertyTableBenchmark;
import com.equinor.neqsim.benchmark.util.BenchmarkFluids;
import java.io.BufferedWriter;
import java.io.OutputStreamWriter;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.zip.GZIPOutputStream;
import neqsim.physicalproperties.system.PhysicalProperties;
import neqsim.thermo.ThermodynamicConstantsInterface;
import neqsim.thermo.component.ComponentEos;
import neqsim.thermo.phase.PhaseEos;
import neqsim.thermo.system.SystemInterface;
import neqsim.thermo.system.SystemSrkEos;
import neqsim.thermodynamicoperations.ThermodynamicOperations;
import neqsim.thermodynamicoperations.flashops.Flash;

/** Untimed diagnostics for the pinned benchmark. The optional stage timers exclude output. */
public final class Export {
  enum Order { SERIAL, COLD, COLD_CONSTRUCTED, ROW, REVERSE }

  private static Field field(Class<?> owner, String name) throws ReflectiveOperationException {
    var result = owner.getDeclaredField(name);
    result.setAccessible(true);
    return result;
  }

  private static void row(BufferedWriter out, StringBuilder line) throws Exception {
    out.append(line);
    out.newLine();
  }

  private static StringBuilder line(Object... values) {
    return append(new StringBuilder(), values);
  }

  private static StringBuilder append(StringBuilder line, Object... values) {
    for (Object value : values) {
      if (line.length() > 0) {
        line.append('\t');
      }
      line.append(value);
    }
    return line;
  }

  private static BufferedWriter writer(Path path) throws Exception {
    return path.toString().endsWith(".gz")
        ? new BufferedWriter(new OutputStreamWriter(new GZIPOutputStream(Files.newOutputStream(path)),
            StandardCharsets.UTF_8))
        : Files.newBufferedWriter(path);
  }

  private static void component(BufferedWriter out, ComponentEos c, double amount) throws Exception {
    row(out, line(c.getName(), c.getIndex(), amount, c.getz(), c.getMolarMass(), c.getTC(), c.getPC(),
        c.getAcentricFactor(), c.getAttractiveTerm().getClass().getSimpleName(), c.getAttractiveTerm().getm(),
        c.geta(), c.getb(), c.getCpA(), c.getCpB(), c.getCpC(), c.getCpD(), c.getCpE(), c.getHID(298.15, false),
        c.getIdealGasAbsoluteEntropy(), c.getReferenceEnthalpy(), c.getVolumeCorrection(), c.getVolumeCorrectionConst(),
        c.getCriticalVolume(), c.getNormalLiquidDensity(), c.getLennardJonesMolecularDiameter(),
        c.getLennardJonesEnergyParameter(), c.getNormalBoilingPoint(), c.getVolumeCorrectionT(),
        c.getLiquidViscosityModel(), c.getLiquidViscosityParameter(0), c.getLiquidViscosityParameter(1),
        c.getLiquidViscosityParameter(2), c.getLiquidViscosityParameter(3)));
  }

  private static void exportModel(Path output) throws Exception {
    var fluid = BenchmarkFluids.wellFluid(true);
    double[] amounts = new double[fluid.getNumberOfComponents()];
    for (int k = 0; k < amounts.length; k++) {
      amounts[k] = fluid.getPhase(0).getComponent(k).getNumberOfmoles();
    }
    fluid.init(0);
    var phase = (PhaseEos) fluid.getPhase(0);
    var methane = new SystemSrkEos(298.15, 50.0);
    methane.addComponent("methane", 10.0);
    methane.init(0);
    try (var out = writer(output.resolve("components.tsv"))) {
      row(out, line("name", "database_index", "moles", "z", "mass_kg_mol", "tc_k", "pc_bar", "omega", "attractive_term",
          "m", "a_bar_scaled_volume2", "b_scaled_volume", "cp_a", "cp_b", "cp_c", "cp_d", "cp_e",
          "h_298_j_mol", "ideal_absolute_s_j_mol_k", "h_reference_j_mol", "volume_correction_scaled",
          "volume_correction_constant", "vc_cm3_mol", "liquid_density_g_cm3", "lj_sigma_angstrom", "lj_epsilon_k",
          "normal_boiling_k", "volume_correction_t_scaled_k", "liquid_viscosity_model", "liquid_viscosity_0",
          "liquid_viscosity_1", "liquid_viscosity_2", "liquid_viscosity_3"));
      for (int k = 0; k < phase.getNumberOfComponents(); k++) {
        component(out, (ComponentEos) phase.getComponent(k), amounts[k]);
      }
      component(out, (ComponentEos) methane.getPhase(0).getComponent(0), 10.0);
    }
    try (var out = writer(output.resolve("interactions.tsv"))) {
      var rule = phase.getMixingRule();
      for (int i = 0; i < phase.getNumberOfComponents(); i++) {
        var values = new StringBuilder();
        for (int j = 0; j < phase.getNumberOfComponents(); j++) {
          append(values, rule.getBinaryInteractionParameter(i, j));
        }
        row(out, values);
      }
    }
    try (var out = writer(output.resolve("model.tsv"))) {
      row(out, line("eos", fluid.getModelName()));
      row(out, line("mixing_rule", phase.getMixingRuleName()));
      row(out, line("total_moles", fluid.getTotalNumberOfMoles()));
      row(out, line("gas_constant", ThermodynamicConstantsInterface.R));
      row(out, line("reference_pressure_bar", ThermodynamicConstantsInterface.referencePressure));
      row(out, line("correct_volume", phase.useVolumeCorrection()));
      row(out, line("multiphase_check", fluid.doMultiPhaseCheck()));
      var pp = phase.getPhysicalProperties();
      row(out, line("reference_temperature_k", ThermodynamicConstantsInterface.referenceTemperature));
      row(out, line("gas_viscosity", pp.getViscosityModel().getClass().getSimpleName()));
      row(out, line("gas_conductivity", pp.getConductivityModel().getClass().getSimpleName()));
      row(out, line("gas_diffusivity", field(PhysicalProperties.class, "diffusivityCalc").get(pp).getClass()
          .getSimpleName()));
    }
    fluid.setTemperature(253.15);
    fluid.setPressure(1.0);
    new ThermodynamicOperations(fluid).TPflash();
    fluid.initProperties();
    try (var out = writer(output.resolve("transport.tsv"))) {
      for (int i = 0; i < fluid.getNumberOfPhases(); i++) {
        var active = fluid.getPhase(i);
        var pp = active.getPhysicalProperties();
        var viscosity = pp.getViscosityModel();
        var conductivity = pp.getConductivityModel();
        var diffusion = field(PhysicalProperties.class, "diffusivityCalc").get(pp);
        row(out, line(active.getPhaseTypeName() + "_classes", pp.getClass().getSimpleName(),
            viscosity.getClass().getSimpleName(), conductivity.getClass().getSimpleName(),
            diffusion.getClass().getSimpleName()));
        if (active.getPhaseTypeName().equals("gas")) {
          var owner = diffusion.getClass().getSuperclass();
          for (String name : new String[] {"binaryMolecularDiameter", "binaryMolecularMass", "binaryEnergyParameter"}) {
            double[][] matrix = (double[][]) field(owner, name).get(diffusion);
            for (int k = 0; k < matrix.length; k++) {
              row(out, new StringBuilder(name + "\t" + k).append("\t").append(
                  java.util.Arrays.toString(matrix[k])));
            }
          }
        }
        for (String name : new String[] {"GVcoef", "viscRefJ", "viscRefK", "cspViscosityCorrectionFactors"}) {
          row(out, line("viscosity_" + name, java.util.Arrays.toString((double[]) field(viscosity.getClass(), name)
              .get(viscosity))));
        }
        for (String name : new String[] {"GVcoef", "condRefJ", "condRefK"}) {
          row(out, line("conductivity_" + name, java.util.Arrays.toString((double[]) field(conductivity.getClass(), name)
              .get(conductivity))));
        }
      }
      row(out, line("interface_class", fluid.getInterphaseProperties().getClass().getSimpleName()));
    }
  }

  private static double[] getters(SystemInterface fluid) {
    return new double[] {fluid.getDensity("kg/m3"), fluid.getEnthalpy("kJ/kg"), fluid.getEntropy("kJ/kgK"),
        fluid.getCp("kJ/kgK"), fluid.getViscosity("cP"), fluid.getThermalConductivity("W/mK"),
        fluid.getSoundSpeed()};
  }

  private static SystemInterface methaneReference(Object model, boolean conductivity) throws Exception {
    if (conductivity) {
      Method getter = model.getClass().getDeclaredMethod("getReferenceSystem");
      getter.setAccessible(true);
      return (SystemInterface) getter.invoke(null);
    }
    Class<?> owner = model.getClass();
    while (owner != Object.class) {
      try {
        return (SystemInterface) field(owner, "referenceSystem").get(model);
      } catch (NoSuchFieldException ignored) {
        owner = owner.getSuperclass();
      }
    }
    throw new NoSuchFieldException("referenceSystem");
  }

  private static void sample(BufferedWriter out, SystemInterface fluid, int i, int j) throws Exception {
    for (int k = 0; k < fluid.getNumberOfPhases(); k++) {
      var phase = (PhaseEos) fluid.getPhase(k);
      var pp = phase.getPhysicalProperties();
      double n = phase.getNumberOfMolesInPhase();
      var values = line(i, j, phase.getPhaseTypeName(), fluid.getCorrectedVolumeFraction(k), phase.getMolarMass(),
          phase.getMolarVolume(), phase.getA() / (n * n), phase.getB() / n, phase.getAT() / (n * n),
          phase.getATT() / (n * n), phase.getdPdTVn(), phase.getdPdVTn() * n, pp.getDensity(),
          phase.getEnthalpy() / n, phase.getEntropy() / n, phase.getCp() / n, phase.getCv() / n,
          pp.getViscosity(), pp.getConductivity(), pp.getKinematicViscosity(), phase.getSoundSpeed());
      for (int m = 0; m < phase.getNumberOfComponents(); m++) {
        append(values, phase.getComponent(m).getLogFugacityCoefficient());
      }
      for (int m = 0; m < phase.getNumberOfComponents(); m++) {
        for (int l = 0; l < phase.getNumberOfComponents(); l++) {
          append(values, pp.getDiffusionCoefficient(m, l));
        }
      }
      // Reevaluate on a clone so that sample getters do not alter continuation state.
      var clone = (PhaseEos) phase.clone();
      var models = clone.getPhysicalProperties();
      Object[] correlations = {models.getViscosityModel(), models.getConductivityModel()};
      models.getViscosityModel().calcViscosity();
      models.getConductivityModel().calcConductivity();
      for (int m = 0; m < correlations.length; m++) {
        var reference = methaneReference(correlations[m], m == 1);
        var selected = reference.getLowestGibbsEnergyPhase();
        append(values, reference.getTemperature(), reference.getPressure(), selected.getZ(),
            selected.getMolarVolume());
      }
      row(out, values);
    }
  }

  private static StringBuilder stateRow(SystemInterface fluid, ThermodynamicOperations ops, Field iterations,
      int i, int j, double t, double p, double[] values, double contribution) throws Exception {
    int count = fluid.getNumberOfPhases();
    Flash operation = (Flash) ops.getOperation();
    var result = line(i, j, t, p, count, values[0], values[1], values[2], values[3], values[4], values[5], values[6],
        contribution, iterations.getInt(operation), String.valueOf(operation.getLastStabilityOutcome())
            .replace('\t', ' '));
    for (int k = 0; k < count; k++) {
      var phase = fluid.getPhase(k);
      append(result, phase.getPhaseTypeName(), fluid.getBeta(k), phase.getZ());
      for (int m = 0; m < phase.getNumberOfComponents(); m++) {
        append(result, phase.getComponent(m).getx());
      }
    }
    return result;
  }

  private static double contribution(double[] v, int count) {
    return v[0] * 1e-3 + v[1] * 1e-3 + v[2] + v[3] + v[4] + v[5] + v[6] * 1e-3 + count;
  }

  private static void offGrid(Path output) throws Exception {
    var pristine = BenchmarkFluids.wellFluid(true);
    double[][] points = {{254.12, 3.9}, {261.63, 130.1}, {283.42, 197.0}, {302.57, 12.34}, {306.58, 168.51},
        {330.12, 59.01}, {352.9, 241.3}, {386.28, 74.32}, {407.33, 105.46}, {422.18, 15.12}};
    Field iterations = field(Flash.class, "iterations");
    double checksum = 0.;
    try (var out = writer(output.resolve("off-grid.tsv.gz"))) {
      for (int j = 0; j < points.length; j++) {
        double t = points[j][0], p = points[j][1];
        var fluid = pristine.clone();
        fluid.setTemperature(t);
        fluid.setPressure(p);
        var ops = new ThermodynamicOperations(fluid);
        ops.TPflash();
        fluid.initProperties();
        double[] values = getters(fluid);
        double term = contribution(values, fluid.getNumberOfPhases());
        checksum += term;
        row(out, stateRow(fluid, ops, iterations, 0, j, t, p, values, term));
      }
    }
    try (var summary = writer(output.resolve("off-grid.summary.tsv"))) {
      row(summary, line("traversal_checksum", checksum));
    }
  }

  private static boolean sampleCell(int i, int j, int temperatures, int pressures) {
    return (i == 0 || i == temperatures / 2 || i == temperatures - 1)
        && (j == 0 || j == pressures / 4 || j == pressures / 2 || j == pressures - 1);
  }

  private static void sweep(Path output, int pressures, int temperatures, Order order, int stopRow, int stopCol) throws Exception {
    String stem = temperatures + "x" + pressures + "-" + order.name().toLowerCase(java.util.Locale.ROOT);
    Field iterations = field(Flash.class, "iterations");
    long construction = 0;
    long flash = 0;
    long thermo = 0;
    long physical = 0;
    long interfaces = 0;
    long assembly = 0;
    long start = System.nanoTime();
    SystemInterface pristine = BenchmarkFluids.wellFluid(true);
    SystemInterface fluid = order == Order.COLD ? pristine.clone() : pristine;
    ThermodynamicOperations ops = new ThermodynamicOperations(fluid);
    construction += System.nanoTime() - start;
    double checksum = 0.0;
    boolean serial = order == Order.SERIAL;
    if (stopRow >= 0) {
      stem += "-replay-" + stopRow + "-" + stopCol;
    }
    try (var out = writer(output.resolve(stem + ".tsv.gz"));
         var samples = serial ? writer(output.resolve(stem + "-phases.tsv.gz")) : null) {
      sweepRows: for (int i = 0; i < temperatures; i++) {
        if (order == Order.ROW) {
          start = System.nanoTime();
          fluid = BenchmarkFluids.wellFluid(true);
          ops = new ThermodynamicOperations(fluid);
          construction += System.nanoTime() - start;
        }
        double t = 273.15 - 20.0 + 170.0 * i / Math.max(1, temperatures - 1);
        fluid.setTemperature(t);
        for (int step = 0; step < pressures; step++) {
          int j = order == Order.REVERSE ? pressures - 1 - step : step;
          double p = 1.0 + 249.0 * j / Math.max(1, pressures - 1);
          if (order == Order.COLD || order == Order.COLD_CONSTRUCTED) {
            start = System.nanoTime();
            fluid = order == Order.COLD ? pristine.clone() : BenchmarkFluids.wellFluid(true);
            ops = new ThermodynamicOperations(fluid);
            construction += System.nanoTime() - start;
            fluid.setTemperature(t);
          }
          fluid.setPressure(p);
          start = System.nanoTime();
          ops.TPflash();
          long end = System.nanoTime();
          flash += end - start;
          fluid.init(2);
          start = System.nanoTime();
          thermo += start - end;
          for (int k = 0; k < fluid.getNumberOfPhases(); k++) {
            fluid.getPhase(k).initPhysicalProperties();
          }
          end = System.nanoTime();
          physical += end - start;
          fluid.calcInterfaceProperties();
          start = System.nanoTime();
          interfaces += start - end;
          double[] v = getters(fluid);
          double term = contribution(v, fluid.getNumberOfPhases());
          checksum += term;
          assembly += System.nanoTime() - start;
          row(out, stateRow(fluid, ops, iterations, i, j, t, p, v, term));
          if (samples != null && (sampleCell(i, j, temperatures, pressures)
              || (i == stopRow && Math.abs(j - stopCol) <= 1))) {
            sample(samples, fluid, i, j);
          }
          if (i == stopRow && j == stopCol + 1) {
            break sweepRows;
          }
        }
      }
    }

    // Run the actual benchmark in a separate process via the "checksum" command.
    try (var summary = writer(output.resolve(stem + ".summary.tsv"))) {
      row(summary, line("traversal_checksum", checksum));
      row(summary, line("construct_ns", construction));
      row(summary, line("flash_ns", flash));
      row(summary, line("thermo_ns", thermo));
      row(summary, line("physical_ns", physical));
      row(summary, line("interface_ns", interfaces));
      row(summary, line("assembly_ns", assembly));
    }
    System.out.println(stem + " " + checksum);
  }

  public static void main(String[] args) throws Exception {
    if (Runtime.version().feature() != 17) {
      throw new IllegalStateException("Use Java 17 for reference generation");
    }
    if (args[0].equals("checksum")) {
      System.out.println(PropertyTableBenchmark.propertyGrid(Integer.parseInt(args[1]), Integer.parseInt(args[2])));
      return;
    }
    Path output = Files.createDirectories(Path.of(args[1]));
    if (args[0].equals("model")) {
      exportModel(output);
    } else if (args[0].equals("off-grid")) {
      offGrid(output);
    } else {
      int stopRow = args.length > 4 ? Integer.parseInt(args[4]) : -1;
      int stopCol = args.length > 5 ? Integer.parseInt(args[5]) : -1;
      sweep(output, Integer.parseInt(args[2]), Integer.parseInt(args[3]), Order.valueOf(args[0]), stopRow, stopCol);
    }
  }
}
