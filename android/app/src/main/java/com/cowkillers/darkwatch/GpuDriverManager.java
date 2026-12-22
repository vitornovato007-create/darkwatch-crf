package com.cowkillers.darkwatch;

import android.content.Context;
import android.net.Uri;
import android.os.Build;

import org.json.JSONObject;

import java.io.BufferedInputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;

// Installs AdrenoTools-compatible driver archives in app-private storage.
// No driver binaries are downloaded or bundled by the application.
final class GpuDriverManager {
    private static final long MAX_UNPACKED_BYTES = 512L * 1024L * 1024L;
    private static final int MAX_ENTRIES = 2048;

    static final class Result {
        final boolean ok;
        final String name;
        final String message;
        final String backend;

        Result(boolean ok, String name, String message, String backend) {
            this.ok = ok;
            this.name = name;
            this.message = message;
            this.backend = backend;
        }
    }

    private GpuDriverManager() {}

    static boolean hasSelectedDriver(Context context, String expectedBackend) {
        File selected = new File(new File(context.getFilesDir(), "gpu_drivers"), "selected");
        if (!selected.isFile()) return false;
        try {
            List<String> lines = Files.readAllLines(selected.toPath(), StandardCharsets.UTF_8);
            if (lines.size() < 4 || !expectedBackend.equals(lines.get(3))) return false;
            File folder = new File(new File(context.getFilesDir(), "gpu_drivers"), lines.get(0));
            File driverDir = lines.get(1).isEmpty() ? folder : new File(folder, lines.get(1));
            return new File(driverDir, lines.get(2)).isFile();
        } catch (Exception e) {
            return false;
        }
    }

    static Result install(Context context, Uri uri) {
        File root = new File(context.getFilesDir(), "gpu_drivers");
        File temporary = new File(root, ".import-" + System.nanoTime());
        try {
            if (!root.exists() && !root.mkdirs()) throw new Exception("Não foi possível criar a pasta interna de drivers.");
            if (!temporary.mkdirs()) throw new Exception("Não foi possível preparar a importação.");

            long total = 0;
            int count = 0;
            InputStream opened = context.getContentResolver().openInputStream(uri);
            if (opened == null) throw new Exception("O arquivo selecionado não pôde ser aberto.");
            try (InputStream raw = opened;
                 ZipInputStream zip = new ZipInputStream(new BufferedInputStream(raw))) {
                for (ZipEntry entry; (entry = zip.getNextEntry()) != null;) {
                    if (++count > MAX_ENTRIES) throw new Exception("O pacote contém arquivos demais.");
                    String name = entry.getName().replace('\\', '/');
                    if (name.startsWith("/") || name.matches("^[A-Za-z]:.*")) throw new Exception("Caminho inválido no ZIP.");
                    File output = new File(temporary, name);
                    String base = temporary.getCanonicalPath() + File.separator;
                    if (!output.getCanonicalPath().startsWith(base)) throw new Exception("O ZIP tentou acessar uma pasta externa.");
                    if (entry.isDirectory()) {
                        if (!output.mkdirs() && !output.isDirectory()) throw new Exception("Não foi possível criar uma pasta do pacote.");
                    } else {
                        File parent = output.getParentFile();
                        if (parent != null && !parent.mkdirs() && !parent.isDirectory())
                            throw new Exception("Não foi possível criar a pasta do driver.");
                        try (FileOutputStream out = new FileOutputStream(output)) {
                            byte[] buffer = new byte[64 * 1024];
                            for (int n; (n = zip.read(buffer)) != -1;) {
                                total += n;
                                if (total > MAX_UNPACKED_BYTES) throw new Exception("O pacote excede o limite de 512 MB descompactados.");
                                out.write(buffer, 0, n);
                            }
                        }
                        // Android's linker must be able to map the imported driver
                        // and its companion libraries as executable shared objects.
                        if (output.getName().endsWith(".so")) {
                            if (!output.setReadable(true, true) || !output.setExecutable(true, true))
                                throw new Exception("Não foi possível aplicar permissões à biblioteca " + output.getName() + ".");
                        }
                    }
                    zip.closeEntry();
                }
            }

            List<File> metas = findNamed(temporary, "meta.json");
            if (metas.size() != 1) throw new Exception("O ZIP precisa conter exatamente um meta.json.");
            File meta = metas.get(0);
            if (meta.length() > 1024L * 1024L) throw new Exception("O meta.json excede 1 MB.");
            JSONObject json;
            try (FileInputStream in = new FileInputStream(meta)) {
                byte[] bytes = new byte[(int) meta.length()];
                int offset = 0;
                while (offset < bytes.length) {
                    int n = in.read(bytes, offset, bytes.length - offset);
                    if (n < 0) break;
                    offset += n;
                }
                json = new JSONObject(new String(bytes, 0, offset, StandardCharsets.UTF_8));
            }

            String name = json.optString("name", "").trim();
            String version = json.optString("driverVersion", "").trim();
            String libraryName = json.optString("libraryName", "").trim();
            int minApi = json.optInt("minApi", 0);
            if (name.isEmpty() || version.isEmpty() || libraryName.isEmpty())
                throw new Exception("O meta.json precisa definir name, driverVersion e libraryName.");
            if (libraryName.contains("/") || libraryName.contains("\\") || !libraryName.endsWith(".so"))
                throw new Exception("O nome da biblioteca do driver é inválido.");
            if (minApi > 0 && Build.VERSION.SDK_INT < minApi)
                throw new Exception("Este driver exige Android API " + minApi + " ou superior.");
            if (json.optInt("schemaVersion", 1) != 1)
                throw new Exception("Versão de formato do pacote não suportada.");

            String lowerLibrary = libraryName.toLowerCase(Locale.ROOT);
            String lowerName = name.toLowerCase(Locale.ROOT);
            String vendor = json.optString("vendor", "").toLowerCase(Locale.ROOT);
            final String backend;
            if (lowerLibrary.contains("panfrost") || lowerLibrary.contains("panvk")
                    || lowerLibrary.contains("mali") || lowerName.contains("panvk")) {
                backend = "mali";
            } else if (vendor.contains("qualcomm") || lowerLibrary.contains("freedreno")
                    || lowerLibrary.contains("adreno") || lowerLibrary.startsWith("vulkan.ad")) {
                backend = "adreno";
            } else {
                throw new Exception("Não foi possível identificar se o pacote é Adreno/Turnip ou Mali/PanVK.");
            }

            File driverDir = meta.getParentFile();
            File library = new File(driverDir, libraryName);
            if (!library.isFile()) throw new Exception("A biblioteca indicada em libraryName não está no pacote.");
            if (!isArm64Elf(library)) throw new Exception("A biblioteca não é um ELF ARM64 Android válido.");

            String id = slug(name) + "-" + slug(version);
            // Save the metadata directory relative to the temporary extraction root
            // before the directory is renamed into its final package location.
            String relative = temporary.toPath().relativize(driverDir.toPath()).toString()
                    .replace(File.separatorChar, '/');
            if (".".equals(relative)) relative = "";
            File destination = new File(root, id);
            deleteRecursively(destination);
            if (!temporary.renameTo(destination)) throw new Exception("Não foi possível finalizar a instalação.");

            File selected = new File(root, "selected");
            File selectedTmp = new File(root, "selected.tmp");
            String selection = id + "\n" + relative + "\n" + libraryName + "\n" + backend + "\n";
            Files.write(selectedTmp.toPath(), selection.getBytes(StandardCharsets.UTF_8));
            if (selected.exists() && !selected.delete()) throw new Exception("Não foi possível atualizar o driver selecionado.");
            if (!selectedTmp.renameTo(selected)) throw new Exception("Não foi possível salvar a seleção do driver.");

            return new Result(true, name + " " + version, "", backend);
        } catch (Exception e) {
            deleteRecursively(temporary);
            return new Result(false, "", e.getMessage() == null ? "Erro ao instalar o driver." : e.getMessage(), "");
        }
    }

    private static boolean isArm64Elf(File file) throws Exception {
        try (FileInputStream in = new FileInputStream(file)) {
            byte[] h = new byte[20];
            int read = in.read(h);
            return read == h.length && h[0] == 0x7f && h[1] == 'E' && h[2] == 'L' && h[3] == 'F'
                    && h[4] == 2 && h[5] == 1 && (h[18] & 0xff) == 183 && h[19] == 0;
        }
    }

    private static List<File> findNamed(File root, String wanted) throws Exception {
        List<File> found = new ArrayList<>();
        findNamedRecursive(root, wanted, found, 0);
        return found;
    }

    private static void findNamedRecursive(File dir, String wanted, List<File> found, int depth) throws Exception {
        if (depth > 4) return;
        File[] children = dir.listFiles();
        if (children == null) return;
        for (File child : children) {
            if (child.isDirectory()) findNamedRecursive(child, wanted, found, depth + 1);
            else if (wanted.equals(child.getName())) found.add(child);
        }
    }

    private static String slug(String value) {
        String result = value.toLowerCase(Locale.ROOT).replaceAll("[^a-z0-9._-]+", "-");
        result = result.replaceAll("^[.-]+|[.-]+$", "");
        return result.isEmpty() ? "driver" : result.substring(0, Math.min(result.length(), 48));
    }

    private static void deleteRecursively(File file) {
        if (file == null || !file.exists()) return;
        File[] children = file.listFiles();
        if (children != null) for (File child : children) deleteRecursively(child);
        file.delete();
    }
}
