const fs = require("fs");
const path = require("path");
const crypto = require("crypto");

const reportDir = path.join(__dirname, "sample-dashboard-test.Report");
const pagesDir = path.join(reportDir, "definition", "pages");
const visualSchema = "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/visualContainer/2.9.0/schema.json";

const id = () => crypto.randomBytes(10).toString("hex");
const pageId = () => "ReportSection" + crypto.randomBytes(12).toString("hex");

function column(table, property) {
  return {
    Column: {
      Expression: { SourceRef: { Entity: table } },
      Property: property
    }
  };
}

function measure(table, property) {
  return {
    Measure: {
      Expression: { SourceRef: { Entity: table } },
      Property: property
    }
  };
}

function aggregation(table, property, functionValue) {
  return {
    Aggregation: {
      Expression: column(table, property),
      Function: functionValue
    }
  };
}

function sourceAggregation(sourceName, property, functionValue) {
  return {
    Aggregation: {
      Expression: {
        Column: {
          Expression: { SourceRef: { Source: sourceName } },
          Property: property
        }
      },
      Function: functionValue
    }
  };
}

function projection(field, queryRef, nativeQueryRef, active = true) {
  return { field, queryRef, nativeQueryRef, active };
}

function baseVisual(name, visualType, x, y, w, h, queryState, objects = {}, visualContainerObjects = {}) {
  return {
    $schema: visualSchema,
    name,
    position: { x, y, z: 1000, height: h, width: w, tabOrder: 1000 },
    visual: {
      visualType,
      query: { queryState },
      objects,
      visualContainerObjects
    }
  };
}

function title(name, text, x, y, w, h) {
  return {
    $schema: visualSchema,
    name,
    position: { x, y, z: 2000, height: h, width: w, tabOrder: 2000 },
    visual: {
      visualType: "textbox",
      objects: {
        general: [{
          properties: {
            paragraphs: [{
              textRuns: [{
                value: text,
                textStyle: {
                  fontFamily: "Segoe UI Semibold",
                  fontSize: "24px",
                  color: "#252423"
                }
              }],
              horizontalTextAlignment: "left"
            }]
          }
        }]
      },
      visualContainerObjects: {
        background: [{ properties: { show: { expr: { Literal: { Value: "false" } } } } }],
        border: [{ properties: { show: { expr: { Literal: { Value: "false" } } } } }],
        padding: [{
          properties: {
            top: { expr: { Literal: { Value: "0D" } } },
            bottom: { expr: { Literal: { Value: "0D" } } },
            left: { expr: { Literal: { Value: "0D" } } },
            right: { expr: { Literal: { Value: "0D" } } }
          }
        }]
      }
    }
  };
}

function slicer(name, table, field, x, y, w = 224, h = 80) {
  return baseVisual(
    name,
    "slicer",
    x,
    y,
    w,
    h,
    {
      Values: {
        projections: [projection(column(table, field), `${table}.${field}`, field)]
      }
    },
    {
      data: [{ properties: { mode: { expr: { Literal: { Value: "'Dropdown'" } } } } }],
      header: [{ properties: { show: { expr: { Literal: { Value: "true" } } }, text: { expr: { Literal: { Value: `'${field.replace(/_/g, " ")}'` } } } } }]
    },
    {
      padding: [{ properties: {
        top: { expr: { Literal: { Value: "8D" } } },
        bottom: { expr: { Literal: { Value: "8D" } } },
        left: { expr: { Literal: { Value: "8D" } } },
        right: { expr: { Literal: { Value: "8D" } } }
      } }]
    }
  );
}

function card(name, table, measureName, x, y, w, h, filters = []) {
  const visual = baseVisual(
    name,
    "cardVisual",
    x,
    y,
    w,
    h,
    {
      Data: {
        projections: [projection(measure(table, measureName), `${table}.${measureName}`, measureName)]
      }
    },
    {
      value: [{ properties: { fontSize: { expr: { Literal: { Value: "28D" } } } }, selector: { id: "default" } }],
      label: [{ properties: { fontSize: { expr: { Literal: { Value: "12D" } } } }, selector: { id: "default" } }]
    },
    {
      background: [{ properties: { show: { expr: { Literal: { Value: "true" } } }, color: { solid: { color: { expr: { Literal: { Value: "'#FFFFFF'" } } } } } } }],
      padding: [{ properties: {
        top: { expr: { Literal: { Value: "8D" } } },
        bottom: { expr: { Literal: { Value: "8D" } } },
        left: { expr: { Literal: { Value: "8D" } } },
        right: { expr: { Literal: { Value: "8D" } } }
      } }]
    }
  );
  if (filters.length) {
    visual.filterConfig = { filters };
  }
  return visual;
}

function chartTitle(visualType, roles) {
  const text = projection => (projection && projection.nativeQueryRef || "")
    .replace(/^(Sum|Average|Count|Min|Max|CountNonNull|Median|StandardDeviation|Variance) of /, "")
    .replace(/_/g, " ");
  const category = roles.Category && roles.Category[0] || roles.Rows && roles.Rows[0];
  const value = roles.Y && roles.Y[0];
  if (visualType === "scatterChart") {
    return `${text(roles.Y && roles.Y[0])} by ${text(roles.X && roles.X[0])}`;
  }
  if (visualType === "lineClusteredColumnComboChart") {
    return `Product count and average ${text(roles.Y2 && roles.Y2[0])} by ${text(category)}`;
  }
  if (visualType === "donutChart") {
    return `${text(value)} by ${text(category)}`;
  }
  if (visualType === "pivotTable") {
    return `Metrics by ${text(category)}`;
  }
  return `${text(value)} by ${text(category)}`;
}

function chart(name, visualType, x, y, w, h, roles, objects = {}, visualContainerObjects = {}, filters = []) {
  const queryState = {};
  for (const [role, projections] of Object.entries(roles)) {
    queryState[role] = { projections };
  }
  const defaultObjects = {};
  if (visualType === "tableEx" || visualType === "pivotTable") {
    defaultObjects.columnHeaders = [{
      properties: {
        autoSizeColumnWidth: { expr: { Literal: { Value: "true" } } },
        columnAdjustment: { expr: { Literal: { Value: "'growToFit'" } } }
      }
    }];
  }
  const visual = baseVisual(
    name,
    visualType,
    x,
    y,
    w,
    h,
    queryState,
    { ...defaultObjects, ...objects },
    {
      ...visualContainerObjects,
      title: [{
        properties: {
          show: { expr: { Literal: { Value: "true" } } },
          text: { expr: { Literal: { Value: `'${chartTitle(visualType, roles)}'` } } },
          fontSize: { expr: { Literal: { Value: "14D" } } },
          fontColor: { solid: { color: { expr: { Literal: { Value: "'#252423'" } } } } }
        }
      }]
    }
  );
  if (filters.length) {
    visual.filterConfig = { filters };
  }
  return visual;
}

function catProjection(table, field) {
  return projection(column(table, field), `${table}.${field}`, field);
}

function measureProjection(table, measureName) {
  return projection(measure(table, measureName), `${table}.${measureName}`, measureName);
}

function aggProjection(table, field, functionValue, label) {
  const fnName = ["Sum", "Average", "Count", "Min", "Max", "CountNonNull", "Median", "StandardDeviation", "Variance"][functionValue];
  return projection(
    aggregation(table, field, functionValue),
    `${fnName}(${table}.${field})`,
    `${fnName} of ${label || field}`
  );
}

function topNFilter(table, field, countTable, countField, count, direction) {
  const querySource = "q";
  const filterSource = "f";
  return {
    name: "Filter" + crypto.randomBytes(12).toString("hex"),
    field: column(table, field),
    type: "TopN",
    filter: {
      Version: 2,
      From: [
        {
          Name: "subquery",
          Expression: {
            Subquery: {
              Query: {
                Version: 2,
                From: [{ Name: querySource, Entity: countTable, Type: 0 }],
                Select: [{
                  Column: {
                    Expression: { SourceRef: { Source: querySource } },
                    Property: field
                  },
                  Name: "field"
                }],
                OrderBy: [{
                  Direction: direction,
                  Expression: sourceAggregation(querySource, countField, countTable === table && countField === "product_code" ? 2 : 0)
                }],
                Top: count
              }
            }
          },
          Type: 2
        },
        { Name: filterSource, Entity: table, Type: 0 }
      ],
      Where: [{
        Condition: {
          In: {
            Expressions: [{
              Column: {
                Expression: { SourceRef: { Source: filterSource } },
                Property: field
              }
            }],
            Table: { SourceRef: { Source: "subquery" } }
          }
        }
      }]
    },
    howCreated: "User"
  };
}

function minimumProductsFilter(table, field, minimum) {
  const sourceName = "s";
  return {
    name: "Filter" + crypto.randomBytes(12).toString("hex"),
    field: column(table, field),
    type: "Advanced",
    filter: {
      Version: 2,
      From: [{ Name: sourceName, Entity: table, Type: 0 }],
      Where: [{
        Condition: {
          Comparison: {
            ComparisonKind: 2,
            Left: {
              Column: {
                Expression: { SourceRef: { Source: sourceName } },
                Property: field
              }
            },
            Right: { Literal: { Value: `${minimum}L` } }
          }
        }
      }]
    },
    howCreated: "User"
  };
}

function matrixGradient(queryRef) {
  return {
    properties: {
      backColor: {
        solid: {
          color: {
            expr: {
              FillRule: {
                Input: { SelectRef: { ExpressionName: queryRef } },
                FillRule: {
                  linearGradient2: {
                    min: { color: { Literal: { Value: "'#DDEEFF'" } } },
                    max: { color: { Literal: { Value: "'#0072B2'" } } },
                    nullColoringStrategy: { strategy: { Literal: { Value: "'noColor'" } } }
                  }
                }
              }
            }
          }
        }
      }
    },
    selector: {
      data: [{ dataViewWildcard: { matchingOption: 1 } }],
      metadata: queryRef
    }
  };
}

function writeVisuals(pagePath, visuals) {
  fs.rmSync(path.join(pagePath, "visuals"), { recursive: true, force: true });
  fs.mkdirSync(path.join(pagePath, "visuals"), { recursive: true });
  for (const visual of visuals) {
    const visualDir = path.join(pagePath, "visuals", visual.name);
    fs.mkdirSync(visualDir, { recursive: true });
    fs.writeFileSync(path.join(visualDir, "visual.json"), JSON.stringify(visual, null, 2));
  }
}

const executiveId = pageId();
const descriptiveId = pageId();
const performanceId = pageId();
const explorerId = pageId();
const pageIds = [executiveId, descriptiveId, performanceId, explorerId];

const executiveSplitSlicer = slicer(id(), "predictions_powerbi", "dataset_split", 1608, 32, 224, 80);
const executiveAccuracyCard = card(
  id(),
  "predictions_powerbi",
  "Test Accuracy",
  348,
  128,
  292,
  140,
  [categoricalFilter("predictions_powerbi", "dataset_split", "test")]
);
const executiveVisuals = [
  title(id(), "NOVA Product Portfolio and Model Health", 32, 32, 920, 80),
  slicer(id(), "predictions_powerbi", "main_category", 1360, 32, 224, 80),
  executiveSplitSlicer,
  card(id(), "predictions_powerbi", "Total Products", 32, 128, 292, 140),
  executiveAccuracyCard,
  card(id(), "predictions_powerbi", "Macro-F1", 664, 128, 292, 140),
  card(id(), "predictions_powerbi", "NOVA 4 Share", 980, 128, 292, 140),
  card(id(), "predictions_powerbi", "Avg Additives", 1296, 128, 292, 140),
  card(id(), "predictions_powerbi", "High Confidence >90% Share", 1612, 128, 292, 140),
  chart(id(), "donutChart", 32, 292, 560, 384, {
    Category: [catProjection("nova_summary", "label")],
    Y: [aggProjection("nova_summary", "products", 0)]
  }),
  chart(id(), "clusteredColumnChart", 616, 292, 1272, 384, {
    Category: [catProjection("nova_summary", "nova_group")],
    Y: [
      aggProjection("nova_summary", "mean_additives_n", 0),
      aggProjection("nova_summary", "mean_energy_kcal", 0),
      aggProjection("nova_summary", "mean_sugars_g", 0),
      aggProjection("nova_summary", "mean_fiber_g", 0),
      aggProjection("nova_summary", "mean_salt_g", 0)
    ]
  }),
  chart(id(), "clusteredBarChart", 32, 700, 1856, 348, {
    Category: [catProjection("predictions_powerbi", "main_category")],
    Y: [aggProjection("predictions_powerbi", "product_code", 2)],
    Series: [catProjection("predictions_powerbi", "actual_nova_group")]
  }, {}, {}, [
    topNFilter("predictions_powerbi", "main_category", "predictions_powerbi", "product_code", 10, 2)
  ])
];

const descriptiveVisuals = [
  title(id(), "Nutrition and Distribution by NOVA Class", 32, 32, 920, 80),
  slicer(id(), "predictions_powerbi", "actual_nova_group", 1360, 32, 224, 80),
  slicer(id(), "predictions_powerbi", "main_category", 1608, 32, 224, 80),
  chart(id(), "pivotTable", 32, 128, 760, 360, {
    Rows: [catProjection("descriptive_by_nova_group", "actual_nova_group")],
    Values: [
      aggProjection("descriptive_by_nova_group", "energy_kcal_100g_mean", 0),
      aggProjection("descriptive_by_nova_group", "sugars_100g_mean", 0),
      aggProjection("descriptive_by_nova_group", "fiber_100g_mean", 0),
      aggProjection("descriptive_by_nova_group", "salt_100g_mean", 0),
      aggProjection("descriptive_by_nova_group", "additives_n_mean", 0)
    ]
  }, {
    values: [
      matrixGradient("Sum(descriptive_by_nova_group.energy_kcal_100g_mean)"),
      matrixGradient("Sum(descriptive_by_nova_group.sugars_100g_mean)"),
      matrixGradient("Sum(descriptive_by_nova_group.fiber_100g_mean)"),
      matrixGradient("Sum(descriptive_by_nova_group.salt_100g_mean)"),
      matrixGradient("Sum(descriptive_by_nova_group.additives_n_mean)")
    ]
  }),
  chart(id(), "clusteredColumnChart", 816, 128, 1072, 360, {
    Category: [catProjection("descriptive_by_nova_group", "actual_nova_group")],
    Y: [
      aggProjection("descriptive_by_nova_group", "energy_kcal_100g_mean", 0),
      aggProjection("descriptive_by_nova_group", "fat_100g_mean", 0),
      aggProjection("descriptive_by_nova_group", "carbohydrates_100g_mean", 0),
      aggProjection("descriptive_by_nova_group", "sugars_100g_mean", 0),
      aggProjection("descriptive_by_nova_group", "fiber_100g_mean", 0),
      aggProjection("descriptive_by_nova_group", "salt_100g_mean", 0)
    ]
  }),
  chart(id(), "columnChart", 32, 512, 460, 260, {
    Category: [catProjection("predictions_powerbi", "additives_n")],
    Y: [aggProjection("predictions_powerbi", "product_code", 2)],
    Series: [catProjection("predictions_powerbi", "actual_label")]
  }),
  chart(id(), "lineClusteredColumnComboChart", 516, 512, 720, 260, {
    Category: [catProjection("predictions_powerbi", "additives_n")],
    Series: [catProjection("predictions_powerbi", "actual_label")],
    Y: [aggProjection("predictions_powerbi", "product_code", 2)],
    Y2: [aggProjection("predictions_powerbi", "sugars_100g", 1)]
  }),
  chart(id(), "barChart", 1260, 512, 628, 260, {
    Category: [catProjection("correlations", "feature")],
    Y: [aggProjection("correlations", "pearson_corr_with_nova", 0)]
  }),
  chart(id(), "tableEx", 32, 796, 1856, 252, {
    Values: [
      catProjection("category_summary", "main_category"),
      aggProjection("category_summary", "products", 0),
      aggProjection("category_summary", "accuracy", 0),
      aggProjection("category_summary", "share_nova_4_pct", 0),
      aggProjection("category_summary", "mean_additives_n", 0)
    ]
  }, {}, {}, [
    topNFilter("category_summary", "main_category", "category_summary", "products", 10, 2)
  ])
];

const performanceSplitSlicer = slicer(id(), "predictions_powerbi", "dataset_split", 1120, 32, 224, 80);
const performanceAccuracyCard = card(
  id(),
  "predictions_powerbi",
  "Test Accuracy",
  32,
  128,
  344,
  140,
  [categoricalFilter("predictions_powerbi", "dataset_split", "test")]
);
const performanceVisuals = [
  title(id(), "Test-Split Prediction Quality and Error Patterns", 32, 32, 920, 80),
  performanceSplitSlicer,
  slicer(id(), "predictions_powerbi", "confidence_band", 1368, 32, 224, 80),
  slicer(id(), "predictions_powerbi", "main_category", 1616, 32, 224, 80),
  performanceAccuracyCard,
  card(id(), "predictions_powerbi", "Macro-F1", 400, 128, 344, 140),
  card(id(), "predictions_powerbi", "Correct", 768, 128, 344, 140),
  card(id(), "predictions_powerbi", "Under-Predicted", 1136, 128, 344, 140),
  card(id(), "predictions_powerbi", "Over-Predicted", 1504, 128, 344, 140),
  chart(id(), "pivotTable", 32, 292, 760, 360, {
    Rows: [catProjection("predictions_powerbi", "actual_nova_group")],
    Columns: [catProjection("predictions_powerbi", "predicted_nova_group")],
    Values: [aggProjection("predictions_powerbi", "product_code", 2)]
  }),
  chart(id(), "clusteredBarChart", 816, 292, 1072, 360, {
    Category: [catProjection("class_metrics_test", "class")],
    Y: [
      aggProjection("class_metrics_test", "precision", 0),
      aggProjection("class_metrics_test", "recall", 0),
      aggProjection("class_metrics_test", "f1-score", 0)
    ]
  }, {}, {}, [
    categoricalValuesFilter("class_metrics_test", "class", ["NOVA 1", "NOVA 2", "NOVA 3", "NOVA 4"])
  ]),
  chart(id(), "donutChart", 32, 676, 480, 372, {
    Category: [catProjection("predictions_powerbi", "error_type")],
    Y: [aggProjection("predictions_powerbi", "product_code", 2)]
  }),
  chart(id(), "columnChart", 536, 676, 480, 372, {
    Category: [catProjection("predictions_powerbi", "confidence_band")],
    Y: [aggProjection("predictions_powerbi", "product_code", 2)]
  }),
  chart(id(), "hundredPercentStackedColumnChart", 1040, 676, 848, 372, {
    Category: [catProjection("predictions_powerbi", "actual_nova_group")],
    Y: [aggProjection("predictions_powerbi", "product_code", 2)],
    Series: [catProjection("predictions_powerbi", "predicted_nova_group")]
  })
];

const explorerVisuals = [
  title(id(), "Explore Products, Prediction Errors, and Category Weakness", 336, 32, 1552, 80),
  slicer(id(), "predictions_powerbi", "error_type", 32, 128, 280, 80),
  slicer(id(), "predictions_powerbi", "confidence_band", 32, 232, 280, 80),
  slicer(id(), "predictions_powerbi", "actual_nova_group", 32, 336, 280, 80),
  slicer(id(), "predictions_powerbi", "predicted_nova_group", 32, 440, 280, 80),
  slicer(id(), "predictions_powerbi", "main_category", 32, 544, 280, 80),
  slicer(id(), "predictions_powerbi", "dataset_split", 32, 648, 280, 80),
  card(id(), "predictions_powerbi", "Filtered Count", 336, 128, 752, 140),
  card(id(), "predictions_powerbi", "Filtered Accuracy", 1112, 128, 776, 140),
  chart(id(), "tableEx", 336, 292, 1552, 424, {
    Values: [
      catProjection("predictions_powerbi", "product_code"),
      catProjection("predictions_powerbi", "main_category"),
      catProjection("predictions_powerbi", "actual_label"),
      catProjection("predictions_powerbi", "predicted_label"),
      catProjection("predictions_powerbi", "is_correct"),
      catProjection("predictions_powerbi", "prediction_confidence"),
      catProjection("predictions_powerbi", "additives_n"),
      catProjection("predictions_powerbi", "energy_kcal_100g"),
      catProjection("predictions_powerbi", "sugars_100g"),
      catProjection("predictions_powerbi", "salt_100g"),
      catProjection("predictions_powerbi", "error_type")
    ]
  }),
  chart(id(), "barChart", 336, 740, 720, 308, {
    Category: [catProjection("category_summary", "main_category")],
    Y: [aggProjection("category_summary", "accuracy", 0)]
  }, {}, {}, [
    minimumProductsFilter("category_summary", "products", 30),
    topNFilter("category_summary", "main_category", "category_summary", "accuracy", 10, 1)
  ]),
  chart(id(), "lineClusteredColumnComboChart", 1080, 740, 808, 308, {
    Category: [catProjection("predictions_powerbi", "additives_n")],
    Series: [catProjection("predictions_powerbi", "error_type")],
    Y: [aggProjection("predictions_powerbi", "product_code", 2)],
    Y2: [aggProjection("predictions_powerbi", "prediction_confidence", 1)]
  })
];

function categoricalValuesFilter(table, field, values) {
  const sourceName = "s";
  return {
    name: "Filter" + crypto.randomBytes(12).toString("hex"),
    field: {
      Column: {
        Expression: { SourceRef: { Entity: table } },
        Property: field
      }
    },
    type: "Categorical",
    filter: {
      Version: 2,
      From: [{ Name: sourceName, Entity: table, Type: 0 }],
      Where: [{
        Condition: {
          In: {
            Expressions: [{ Column: { Expression: { SourceRef: { Source: sourceName } }, Property: field } }],
            Values: values.map(value => [{ Literal: { Value: `'${value}'` } }])
          }
        }
      }]
    },
    howCreated: "User"
  };
}

function categoricalFilter(table, field, value) {
  return categoricalValuesFilter(table, field, [value]);
}

const specs = [
  [executiveId, "Executive Overview", executiveVisuals, null, [
    { source: executiveSplitSlicer.name, target: executiveAccuracyCard.name, type: "NoFilter" }
  ]],
  [descriptiveId, "Descriptive Analysis", descriptiveVisuals, null, []],
  [performanceId, "Prediction Performance", performanceVisuals, categoricalFilter("predictions_powerbi", "dataset_split", "test"), [
    { source: performanceSplitSlicer.name, target: performanceAccuracyCard.name, type: "NoFilter" }
  ]],
  [explorerId, "Product Explorer", explorerVisuals, null, []]
];

fs.mkdirSync(pagesDir, { recursive: true });
for (const entry of fs.readdirSync(pagesDir)) {
  fs.rmSync(path.join(pagesDir, entry), { recursive: true, force: true });
}

for (const [pageNameId, displayName, visuals, pageFilter, visualInteractions] of specs) {
  const pagePath = path.join(pagesDir, pageNameId);
  fs.mkdirSync(pagePath, { recursive: true });
  const page = {
    $schema: "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/page/2.1.0/schema.json",
    name: pageNameId,
    displayName,
    displayOption: "FitToPage",
    height: 1080,
    width: 1920
  };
  if (pageFilter) {
    page.filterConfig = { filters: [pageFilter] };
  }
  if (visualInteractions.length) {
    page.visualInteractions = visualInteractions;
  }
  fs.writeFileSync(path.join(pagePath, "page.json"), JSON.stringify(page, null, 2));
  writeVisuals(pagePath, visuals);
}

fs.writeFileSync(path.join(pagesDir, "pages.json"), JSON.stringify({
  $schema: "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/pagesMetadata/1.1.0/schema.json",
  pageOrder: pageIds,
  activePageName: pageIds[0]
}, null, 2));

console.log(JSON.stringify({ reportDir, pages: specs.map(([id, name]) => ({ id, name })) }, null, 2));
