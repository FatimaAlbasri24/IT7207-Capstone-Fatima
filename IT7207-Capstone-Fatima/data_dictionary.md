# Data dictionary

Source: AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository, DOI [10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C), CC BY 4.0. 10,000 synthetic records.

| Column in CSV | Client field | Unit or values | Use |
|---|---|---|---|
| Type | `type` | L, M, H | Input, one-hot encoded |
| Air temperature [K] | `air_temperature` | Kelvin | Input |
| Process temperature [K] | `process_temperature` | Kelvin | Input |
| Rotational speed [rpm] | `rotational_speed` | rpm | Input |
| Torque [Nm] | `torque` | Nm | Input |
| Tool wear [min] | `tool_wear` | minutes | Input |
| Machine failure | - | 1 = failure, 0 = no failure | Target |
| UDI, Product ID | - | identifiers | Excluded |
| TWF, HDF, PWF, OSF, RNF | - | failure-mode flags | Excluded: they could give away the target |

Feature order sent to the model: `type_L, type_M, type_H, air_temperature, process_temperature, rotational_speed, torque, tool_wear`.
