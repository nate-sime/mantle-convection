# Computational geophysics examples with [DOLFINx](https://github.com/FEniCS/dolfinx)

All examples are written to be compatible with DOLFINx `v0.11.0`. For
example, using the `dolfinx/dolfinx:v0.11.0` docker image, the additional
Python dependencies may be installed with

```bash
pip install geomdl pandas adios4dolfinx
```

| Example                                           | Image                                                                                                                                                              |
|---------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [Sectant cell convection](./sectant-convection)   | ![sectant](sectant-convection/img/sectant_convection.gif)                                                                                                          |
| [Porosity shear bands](./shearbands)              | ![shearbands](shearbands/img/shearbands3d.gif)                                                                                                                     |
| [Subduction zone](./subduction-zone)              | ![subduction zone](subduction-zone/img/evolving2d.gif)                                                                                                             |
| [Thermal buoyancy benchmarks](./thermal-buoyancy) | ![T4_temp](thermal-buoyancy/img/Tosi_4_temperature.png) ![T4_temp](thermal-buoyancy/img/Tosi_4_velocity.png) ![T4_temp](thermal-buoyancy/img/Tosi_4_viscosity.png) |
