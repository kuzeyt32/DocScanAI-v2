package com.docscanai.v2.models

/** Tier classification for downloadable models. */
enum class ModelTier { OPTIONAL }

/** One downloadable file belonging to a [ModelSpec]. */
data class ModelFile(
    val name: String,
    val url: String,
    val sha256: String,
    val bytes: Long
)

/** Immutable description of a downloadable on-device model artifact. */
data class ModelSpec(
    val id: String,
    val displayName: String,
    val fileName: String,
    val approxSizeBytes: Long,
    val downloadUrl: String,
    val sha256: String,
    val tier: ModelTier,
    val license: String,
    val sourceRepository: String,
    val files: List<ModelFile> = emptyList(),
    val userFacing: Boolean = true
) {
    fun allFiles(): List<ModelFile> =
        if (files.isNotEmpty()) files
        else listOf(ModelFile(fileName, downloadUrl, sha256, approxSizeBytes))
}

/**
 * Clean DocScan AI v2 model registry.
 *
 * Page detection uses the bundled **256×256 Dual-Head Live Student W16 ONNX** (`Apache-2.0`,
 * `probs` + `doc_prob`) under `assets/models/live_student_256_w16.onnx` plus the bundled
 * **Stage-2 ConvNeXt-Small 640 Static INT8 QDQ ONNX** for high-accuracy capture refinement, so detection works
 * offline out of the box. Only **UVDoc 45x31 grid dewarp** (~31.8 MB, Apache-2.0) is offered as
 * an optional one-time download for curved-page flattening.
 */
class ModelRegistry {

    val models: List<ModelSpec> = listOf(
        ModelSpec(
            id = ID_M2_DEWARP_GRID,
            displayName = "UVDoc curved-page flattening (45x31 grid)",
            fileName = M2_DEWARP_GRID_GRAPH_NAME,
            approxSizeBytes = M2_DEWARP_GRID_TOTAL_BYTES,
            downloadUrl = M2_DEWARP_GRID_URL,
            sha256 = M2_DEWARP_GRID_SHA256,
            tier = ModelTier.OPTIONAL,
            license = "Apache-2.0",
            sourceRepository = "https://huggingface.co/fredcallagan/uvdoc-grid-onnx",
            files = listOf(
                ModelFile(
                    name = M2_DEWARP_GRID_GRAPH_NAME,
                    url = M2_DEWARP_GRID_URL,
                    sha256 = M2_DEWARP_GRID_SHA256,
                    bytes = M2_DEWARP_GRID_GRAPH_BYTES
                ),
                ModelFile(
                    name = M2_DEWARP_GRID_DATA_NAME,
                    url = M2_DEWARP_GRID_DATA_URL,
                    sha256 = M2_DEWARP_GRID_DATA_SHA256,
                    bytes = M2_DEWARP_GRID_DATA_BYTES
                )
            ),
            userFacing = true
        )
    )

    fun byId(id: String): ModelSpec? = models.firstOrNull { it.id == id }

    /** Downloadable optional models offered on the onboarding screen. */
    val downloadableSpecs: List<ModelSpec> = models.filter { it.userFacing }

    companion object {
        /** Bundled Dual-Head 256x256 Live Student W16 ONNX (`probs` + `doc_prob`, pure XNNPACK). */
        const val BUNDLED_LIVE_STUDENT_ASSET_PATH = "models/live_student_256_w16.onnx"
        const val BUNDLED_LIVE_STUDENT_DIR = "live_student_256_w16"
        const val BUNDLED_LIVE_STUDENT_FILE_NAME = "live_student_256_w16.onnx"

        /** Bundled FairScan v1.2.0 FP32 ONNX asset contract (legacy fallback if live student absent). */
        const val BUNDLED_FAIRSCAN_ASSET_PATH = "models/fairscan_v1.2.0_fp32.onnx"
        const val BUNDLED_FAIRSCAN_DIR = "fairscan_v12_fp32"
        const val BUNDLED_FAIRSCAN_FILE_NAME = "fairscan_v1.2.0_fp32.onnx"

        /** Bundled Stage-2 ConvNeXt-Small FPN Static INT8 QDQ ONNX (640x640 capture-only segmenter). */
        const val BUNDLED_STAGE2_ASSET_PATH = "models/stage2_convnext_small_640_int8.onnx"
        const val BUNDLED_STAGE2_DIR = "stage2_convnext_small_640_int8"
        const val BUNDLED_STAGE2_FILE_NAME = "stage2_convnext_small_640_int8.onnx"

        /** Bundled MobileCLIP2-S0 W16 vision encoder + precomputed prompt bank (doc presence gate). */
        const val BUNDLED_DOC_GATE_ASSET_PATH = "models/mobileclip2_s0_vision_w16.onnx"
        const val BUNDLED_DOC_GATE_DIR = "mobileclip2_s0_w16"
        const val BUNDLED_DOC_GATE_FILE_NAME = "mobileclip2_s0_vision_w16.onnx"
        const val BUNDLED_DOC_GATE_PROMPTS_ASSET_PATH = "models/doc_gate_prompts_v1.bin"

        /** Optional one-time downloaded UVDoc 45x31 grid dewarp model (graph + sidecar). */
        const val ID_M2_DEWARP_GRID = "m2_dewarp_grid"
        const val M2_DEWARP_GRID_GRAPH_NAME = "UVDoc_grid.onnx"
        const val M2_DEWARP_GRID_DATA_NAME = "UVDoc_grid.onnx.data"

        const val M2_DEWARP_GRID_URL =
            "https://huggingface.co/fredcallagan/uvdoc-grid-onnx/resolve/main/UVDoc_grid.onnx"
        const val M2_DEWARP_GRID_SHA256 =
            "044b406398e8accf2b8c896043f22d318221e443bb095c55d184e97f3eb003f7"

        const val M2_DEWARP_GRID_DATA_URL =
            "https://huggingface.co/fredcallagan/uvdoc-grid-onnx/resolve/main/UVDoc_grid.onnx.data"
        const val M2_DEWARP_GRID_DATA_SHA256 =
            "3a58a04944e59578200d7b0ed02ccb3ade934e9d88efa21454fbb8b53fa40f02"

        const val M2_DEWARP_GRID_GRAPH_BYTES = 242_890L
        const val M2_DEWARP_GRID_DATA_BYTES = 31_588_352L
        const val M2_DEWARP_GRID_TOTAL_BYTES =
            M2_DEWARP_GRID_GRAPH_BYTES + M2_DEWARP_GRID_DATA_BYTES

        const val PLACEHOLDER_SHA256 = "REPLACE_WITH_SHA256"
    }
}
