
# Geospatial Analysis Guide

## 1. Overview

Geospatial analysis connects satellite image pixels with real-world geographic locations.

The project uses Rasterio, GeoPandas, and Shapely to support geospatial processing.

## 2. GeoTIFF Metadata

GeoTIFF files can contain:

- Coordinate Reference System (CRS)
- Affine transformation
- Raster dimensions
- Geographic bounds
- Pixel resolution
- Number of image bands

These properties are important for accurate geographic analysis.

## 3. Coordinate Reference Systems

A CRS defines how geographic coordinates correspond to positions on Earth.

Common examples:

| CRS | Description |
|---|---|
| EPSG:4326 | WGS 84 geographic coordinates |
| EPSG:3857 | Web Mercator |
| EPSG:32643 | WGS 84 / UTM Zone 43N |

Use a suitable projected CRS when calculating areas and distances.

## 4. Pixel Area

For a projected raster with an affine transform, pixel area can be calculated using:

```text id="2qeqx1"
Pixel Area = abs(a × e - b × d)
```

Where `a`, `b`, `d`, and `e` are coefficients of the affine transformation.

The resulting units depend on the CRS units.

## 5. Geographic Processing Workflow

1. Load the GeoTIFF.
2. Read its CRS.
3. Read its affine transform.
4. Validate raster dimensions.
5. Calculate pixel area where appropriate.
6. Convert masks into geographic features.
7. Generate geographic summaries.

## 6. Important Considerations

- Do not calculate square metres directly from longitude and latitude degrees.
- Check whether the projected CRS uses metres.
- Confirm that segmentation masks match the original raster grid.
- Account for raster alignment and resolution.
- Use appropriate equal-area projections for regional or large-area measurements.

## 7. Project Modules

The main implementation is in:

`src/geospatial.py`

## 8. Future Improvements

- CRS reprojection
- Geographic area reports
- Vector export to GeoJSON
- Interactive map visualization
- Multi-raster spatial analysis
- Improved handling of geographic and projected area measurements

## 9. Accuracy Disclaimer

Geospatial calculations are only as reliable as the source metadata, coordinate system, raster alignment, and processing methodology.
