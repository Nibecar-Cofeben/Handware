package com.nibecarcofeben.handware

import android.annotation.SuppressLint
import android.app.Activity
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.graphics.ImageDecoder
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.MediaStore
import android.webkit.ValueCallback
import android.webkit.WebChromeClient
import android.webkit.WebResourceRequest
import android.webkit.WebResourceResponse
import android.webkit.WebSettings
import android.webkit.WebView
import android.webkit.WebViewClient
import android.widget.FrameLayout
import androidx.activity.ComponentActivity
import androidx.activity.OnBackPressedCallback
import androidx.activity.result.contract.ActivityResultContracts
import androidx.core.content.FileProvider
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.webkit.WebViewAssetLoader
import java.io.ByteArrayInputStream
import java.io.File
import java.io.FileOutputStream
import kotlin.math.max
import kotlin.math.roundToInt

class MainActivity : ComponentActivity() {

    private lateinit var webView: WebView
    private var filePathCallback: ValueCallback<Array<Uri>>? = null
    private var pendingCameraUri: Uri? = null

    private fun normalizeUriToJpeg(sourceUri: Uri): Uri {
        val maxSide = 2800
        // Limpiar temporales viejos para evitar acumular MB en caché
        try {
            val cutoff = System.currentTimeMillis() - 10 * 60 * 1000L
            cacheDir.listFiles()?.forEach { f ->
                if ((f.name.startsWith("upload_") || f.name.startsWith("camera_")) && f.lastModified() < cutoff) {
                    f.delete()
                }
            }
        } catch (_: Exception) {}
        val bitmap: Bitmap = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            val source = ImageDecoder.createSource(contentResolver, sourceUri)
            ImageDecoder.decodeBitmap(source) { decoder, info, _ ->
                decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                val w = info.size.width
                val h = info.size.height
                val largest = max(w, h)
                if (largest > maxSide) {
                    val ratio = maxSide.toFloat() / largest.toFloat()
                    decoder.setTargetSize(
                        (w * ratio).roundToInt().coerceAtLeast(1),
                        (h * ratio).roundToInt().coerceAtLeast(1)
                    )
                }
            }
        } else {
            val raw = contentResolver.openInputStream(sourceUri)?.use {
                BitmapFactory.decodeStream(it)
            } ?: return sourceUri
            val largest = max(raw.width, raw.height)
            if (largest > maxSide) {
                val ratio = maxSide.toFloat() / largest.toFloat()
                Bitmap.createScaledBitmap(
                    raw,
                    (raw.width * ratio).roundToInt().coerceAtLeast(1),
                    (raw.height * ratio).roundToInt().coerceAtLeast(1),
                    true
                )
            } else {
                raw
            }
        }

        val outFile = File(cacheDir, "upload_${System.currentTimeMillis()}.jpg")
        FileOutputStream(outFile).use { fos ->
            bitmap.compress(Bitmap.CompressFormat.JPEG, 92, fos)
        }
        return FileProvider.getUriForFile(this, "$packageName.fileprovider", outFile)
    }

    private val fileChooserLauncher = registerForActivityResult(
        ActivityResultContracts.StartActivityForResult()
    ) { result ->
        val callback = filePathCallback
        filePathCallback = null
        val camUri = pendingCameraUri
        pendingCameraUri = null
        if (callback == null) return@registerForActivityResult

        if (result.resultCode == Activity.RESULT_OK) {
            val pickedUri = result.data?.data
                ?: result.data?.clipData?.let { if (it.itemCount > 0) it.getItemAt(0).uri else null }
                ?: camUri
            if (pickedUri != null) {
                val normalized = try {
                    normalizeUriToJpeg(pickedUri)
                } catch (_: Exception) {
                    pickedUri
                }
                callback.onReceiveValue(arrayOf(normalized))
                return@registerForActivityResult
            }
        }
        callback.onReceiveValue(null)
    }

    @SuppressLint("SetJavaScriptEnabled")
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        WindowCompat.getInsetsController(window, window.decorView).isAppearanceLightStatusBars = true
        WindowCompat.getInsetsController(window, window.decorView).isAppearanceLightNavigationBars = true

        val assetsHandler = WebViewAssetLoader.AssetsPathHandler(this)
        val mimeFixHandler = WebViewAssetLoader.PathHandler { path ->
            val resp = assetsHandler.handle(path) ?: return@PathHandler null
            val lower = path.lowercase()
            val fixedMime = when {
                lower.endsWith(".wasm") -> "application/wasm"
                lower.endsWith(".mjs") -> "text/javascript"
                lower.endsWith(".js") -> "text/javascript"
                lower.endsWith(".onnx") -> "application/octet-stream"
                lower.endsWith(".json") -> "application/json"
                lower.endsWith(".txt") -> "text/plain"
                lower.endsWith(".svg") -> "image/svg+xml"
                lower.endsWith(".css") -> "text/css"
                lower.endsWith(".html") -> "text/html"
                else -> resp.mimeType
            }
            val encoding = if (
                fixedMime.startsWith("text/") ||
                fixedMime == "application/json" ||
                fixedMime == "image/svg+xml"
            ) {
                "utf-8"
            } else {
                resp.encoding
            }
            WebResourceResponse(
                fixedMime,
                encoding,
                200,
                "OK",
                mapOf("Access-Control-Allow-Origin" to "*"),
                resp.data
            )
        }

        val assetLoader = WebViewAssetLoader.Builder()
            .addPathHandler("/assets/", mimeFixHandler)
            .build()

        webView = WebView(this).apply {
            setBackgroundColor(Color.WHITE)
            settings.javaScriptEnabled = true
            settings.domStorageEnabled = true
            settings.allowFileAccess = false
            settings.allowContentAccess = true
            settings.cacheMode = WebSettings.LOAD_DEFAULT
            settings.useWideViewPort = true
            settings.loadWithOverviewMode = true
            settings.setSupportZoom(false)

            webViewClient = object : WebViewClient() {
                override fun shouldInterceptRequest(
                    view: WebView,
                    request: WebResourceRequest
                ): WebResourceResponse? {
                    val uri = request.url
                    val scheme = uri.scheme?.lowercase() ?: ""
                    if (scheme == "blob" || scheme == "data" || scheme == "content" || scheme == "file") {
                        return null
                    }
                    if (uri.host == "appassets.androidplatform.net") {
                        return assetLoader.shouldInterceptRequest(uri)
                    }
                    // Bloquear tráfico externo: app 100% offline
                    return WebResourceResponse(
                        "text/plain",
                        "utf-8",
                        403,
                        "Offline Only",
                        emptyMap(),
                        ByteArrayInputStream(ByteArray(0))
                    )
                }
            }

            webChromeClient = object : WebChromeClient() {
                override fun onShowFileChooser(
                    webView: WebView,
                    callback: ValueCallback<Array<Uri>>,
                    fileChooserParams: FileChooserParams
                ): Boolean {
                    filePathCallback?.onReceiveValue(null)
                    filePathCallback = callback

                    val galleryIntent = Intent(Intent.ACTION_GET_CONTENT).apply {
                        addCategory(Intent.CATEGORY_OPENABLE)
                        type = "image/*"
                        putExtra(Intent.EXTRA_MIME_TYPES, arrayOf("image/*", "image/heic", "image/heif"))
                    }

                    val camFile = File(cacheDir, "camera_${System.currentTimeMillis()}.jpg")
                    val camUri = FileProvider.getUriForFile(
                        this@MainActivity,
                        "$packageName.fileprovider",
                        camFile
                    )
                    pendingCameraUri = camUri
                    val cameraIntent = Intent(MediaStore.ACTION_IMAGE_CAPTURE).apply {
                        putExtra(MediaStore.EXTRA_OUTPUT, camUri)
                        addFlags(Intent.FLAG_GRANT_WRITE_URI_PERMISSION or Intent.FLAG_GRANT_READ_URI_PERMISSION)
                    }

                    val chooser = Intent.createChooser(galleryIntent, "Elegir o sacar foto").apply {
                        putExtra(Intent.EXTRA_INITIAL_INTENTS, arrayOf(cameraIntent))
                    }

                    return try {
                        fileChooserLauncher.launch(chooser)
                        true
                    } catch (_: Exception) {
                        filePathCallback = null
                        pendingCameraUri = null
                        false
                    }
                }
            }
        }

        val root = FrameLayout(this).apply {
            setBackgroundColor(Color.WHITE)
            addView(
                webView,
                FrameLayout.LayoutParams(
                    FrameLayout.LayoutParams.MATCH_PARENT,
                    FrameLayout.LayoutParams.MATCH_PARENT
                )
            )
        }

        ViewCompat.setOnApplyWindowInsetsListener(root) { view, windowInsets ->
            val bars = windowInsets.getInsets(
                WindowInsetsCompat.Type.systemBars() or
                    WindowInsetsCompat.Type.displayCutout() or
                    WindowInsetsCompat.Type.ime()
            )
            view.setPadding(bars.left, bars.top, bars.right, bars.bottom)
            windowInsets
        }

        setContentView(root)
        ViewCompat.requestApplyInsets(root)

        onBackPressedDispatcher.addCallback(this, object : OnBackPressedCallback(true) {
            override fun handleOnBackPressed() {
                webView.evaluateJavascript(
                    "(function(){ try { return (window.handwareHandleBack && window.handwareHandleBack()) ? 'handled' : 'exit'; } catch(e) { return 'exit'; } })()"
                ) { result ->
                    if (result != "\"handled\"") {
                        if (webView.canGoBack()) {
                            webView.goBack()
                        } else {
                            finish()
                        }
                    }
                }
            }
        })

        if (savedInstanceState == null) {
            webView.loadUrl("https://appassets.androidplatform.net/assets/handware/index.html")
        } else {
            webView.restoreState(savedInstanceState)
        }
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        webView.saveState(outState)
    }

    override fun onDestroy() {
        filePathCallback?.onReceiveValue(null)
        filePathCallback = null
        webView.destroy()
        super.onDestroy()
    }
}
