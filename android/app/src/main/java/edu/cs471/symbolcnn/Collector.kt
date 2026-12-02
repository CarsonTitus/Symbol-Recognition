package edu.cs471.symbolcnn

import android.content.Context
import android.graphics.Bitmap
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Collector - saves the picture inside the aiming box as a labeled photo for our own dataset.
 *
 * In collect mode the user taps the button for what the shape REALLY is. The boxed picture
 * (exactly what the model sees, before shrinking to 224x224) is saved as a JPEG, and a row
 * is added to metadata.csv in the format of data/metadata_template.csv:
 *
 *   <phone>/Android/data/edu.cs471.symbolcnn/files/collect/
 *       triangle/  quadrilateral/  ellipse/  unknown_symbol/     the photos
 *       metadata.csv                                             one row per photo
 *
 * Copy them to the tower with adb, then run scripts/import_collected.py (README).
 */
class Collector(context: Context) {

    val folder: File = File(context.getExternalFilesDir(null), "collect")
    private val metadata = File(folder, "metadata.csv")
    private val stamp = SimpleDateFormat("yyyyMMdd_HHmmss_SSS", Locale.US)

    /** Saves one photo. Returns how many photos of that class have been saved so far. */
    fun save(square: Bitmap, label: String, drawerId: String, appAnswer: String): Int {
        val classFolder = File(folder, label).apply { mkdirs() }
        val name = "${label}_${stamp.format(Date())}.jpg"
        // Keep enough detail for thin pen lines, but don't store huge files.
        val side = minOf(square.width, 1024)
        val picture = if (square.width > side) Bitmap.createScaledBitmap(square, side, side, true) else square
        File(classFolder, name).outputStream().use { picture.compress(Bitmap.CompressFormat.JPEG, 92, it) }

        if (!metadata.exists()) {
            metadata.writeText("filename,class,drawer_id,pen,surface,distance_m,angle_deg,lighting,notes\n")
        }
        // pen/surface/distance/angle/lighting are left blank; fill them in later if useful.
        metadata.appendText("$name,$label,$drawerId,,,,,,pixel app; app said $appAnswer\n")
        return classFolder.listFiles()?.size ?: 0
    }
}
