import java.io.*;
import java.lang.instrument.Instrumentation;
import java.lang.reflect.*;
import java.nio.file.*;
import java.util.*;
import java.util.concurrent.*;

public final class PhotoSurvey {
    private static Path output;
    private static Object mc, server, options;
    private static boolean oldHud, oldPause, switched;
    private static String restorePosition, restoreTime, restoreMode;

    public static void premain(String directory, Instrumentation instrument) {
        output = Path.of(new String(Base64.getUrlDecoder().decode(directory), java.nio.charset.StandardCharsets.UTF_8));
        Thread worker = new Thread(() -> {
            try { run(instrument); }
            catch (Throwable t) {
                StringWriter out = new StringWriter();
                t.printStackTrace(new PrintWriter(out));
                log(out.toString());
            } finally {
                try {
                    if (switched) {
                        on(server, () -> { command(restoreMode); command(restorePosition); command(restoreTime); return null; });
                        on(mc, () -> {
                            field(options, "f_92062_").setBoolean(options, oldHud);
                            field(options, "f_92126_").setBoolean(options, oldPause);
                            return null;
                        });
                        Thread.sleep(1200);
                    }
                    if (mc!=null) on(mc, () -> { call(mc,"m_91395_"); return null; });
                    log("FINISHED");
                } catch (Throwable t) { log("RESTORE ERROR "+t); }
            }
        }, "BF2 map photography");
        worker.setDaemon(true);worker.start();
    }
    private static void log(String s) {
        try { Files.writeString(output.resolve("survey.log"),s+"\n",StandardOpenOption.CREATE,StandardOpenOption.APPEND); }
        catch(IOException ignored) {}
    }
    private static Field field(Object o,String n) throws Exception { return o.getClass().getField(n); }
    private static Object call(Object o,String n,Object... args) throws Exception {
        Class<?> cls=o instanceof Class<?> c?c:o.getClass();
        for(Method m:cls.getMethods()) if(m.getName().equals(n)&&m.getParameterCount()==args.length) {
            try { return m.invoke(o instanceof Class<?>?null:o,args); }
            catch(IllegalArgumentException ex) { continue; }
        }
        throw new NoSuchMethodException(cls.getName()+"."+n);
    }
    private static <T> T on(Object executor, Callable<T> job) throws Exception {
        FutureTask<T> task=new FutureTask<>(job);
        ((Executor)executor).execute(task);
        return task.get(90,TimeUnit.SECONDS);
    }
    private static void command(String cmd) throws Exception {
        Object source=call(call(server,"m_129893_"),"m_81324_");
        call(call(server,"m_129892_"),"m_230957_",source,cmd);
    }
    private static void run(Instrumentation instrument) throws Exception {
        var itinerary=Files.readAllLines(output.resolve("camera.tsv"));
        restorePosition=itinerary.get(0);restoreTime=itinerary.get(1);restoreMode=itinerary.get(2);
        log("Waiting for local Quick Play world");
        long end=System.nanoTime()+TimeUnit.MINUTES.toNanos(6);
        Class<?> game=null;
        Path sessionLog=output.getParent().resolve("photo-game.log");
        boolean joined=false;
        while(System.nanoTime()<end && server==null) {
            Thread.sleep(1400);
            if(!joined){
                try(var lines=Files.lines(sessionLog,java.nio.charset.StandardCharsets.ISO_8859_1)){joined=lines.anyMatch(line->line.contains("logged in with entity id"));}
                catch(IOException ignored){}
                if(!joined)continue;
            }
            if(game==null)for(Class<?> c:instrument.getAllLoadedClasses()) if(c.getName().equals("net.minecraft.client.Minecraft")) {game=c;break;}
            if(game==null)continue;
            Thread.currentThread().setContextClassLoader(game.getClassLoader());
            Object client=call(game,"m_91087_");if(client==null)continue;mc=client;
            server=on(mc,()->{
                if(field(mc,"f_91074_").get(mc)==null||field(mc,"f_91073_").get(mc)==null)return null;
                return call(mc,"m_91092_");
            });
        }
        if(server==null)throw new IllegalStateException("Singleplayer world did not open");
        on(mc,()->{
            options=field(mc,"f_91066_").get(mc);
            oldHud=field(options,"f_92062_").getBoolean(options);
            oldPause=field(options,"f_92126_").getBoolean(options);
            field(options,"f_92062_").setBoolean(options,true);
            field(options,"f_92126_").setBoolean(options,false);switched=true;
            Object screen=field(mc,"f_91080_").get(mc);
            if(screen!=null&&screen.getClass().getSimpleName().equals("PauseScreen"))call(mc,"m_91152_",(Object)null);
            return null;
        });
        on(server,()->{command("gamemode spectator @p"); command("time set 6500");return null;});
        Thread.sleep(2000);
        Class<?> shot=Class.forName("net.minecraft.client.Screenshot",true,mc.getClass().getClassLoader());
        for(String line:itinerary.subList(3,itinerary.size())) {
            String[] item=line.split("\t");on(server,()->{command(item[1]);return null;});
            Thread.sleep(Integer.parseInt(item[2]));
            on(mc,()->{
                Object frame=call(shot,"m_92279_",call(mc,"m_91385_"));
                try{call(frame,"m_85056_",output.resolve(item[0]+".png").toFile());}
                finally{call(frame,"close");}
                return null;
            });
            log("CAPTURE "+item[0]);
        }
    }
}
