# SuperCollider Coding Conventions

## `var` Declaration Rules

**CRITICAL:** In SuperCollider, `var` declarations **must** appear at the beginning of a function block, before any executable code.

### Correct

```supercollider
// ✅ All vars declared at top of function
Routine {
    var model, synth, controlBus, audioBus, level, isReasonable;
    var sensorVal = 0.5;
    
    model = NN("/path/to/model.ts");
    level = oscillography(server, audioBus, 0.1);
    // ...
}
```

```supercollider
// ✅ Vars at top of SynthDef function
SynthDef(\example, { |out=0|
    var audio, env, controls;
    
    audio = SinOsc.ar(440);
    env = EnvGen.kr(Env.perc);
    Out.ar(out, audio * env);
}).add;
```

### Incorrect

```supercollider
// ❌ ERROR: var after executable code
Routine {
    var model;
    
    model = NN("/path/to/model.ts");
    var level = oscillography(server, audioBus, 0.1);  // SYNTAX ERROR!
}
```

```supercollider
// ❌ ERROR: var in middle of if block
if (condition, {
    var x = 1;  // OK - top of this function
    var y = 2;  // OK - top of this function
}, {
    var z = 3;  // OK - top of this OTHER function
    var x = 4;  // ERROR - x already declared above
});
```

### Scope Rules

- Each function block (`{ }`) has its own scope
- `var` declarations are local to their function block
- Nested functions need their own `var` declarations at their own top

```supercollider
// ✅ Nested functions with separate var scopes
outerFunc = {
    var x = 1;  // Outer scope
    
    innerFunc = {
        var x = 2;  // Inner scope - different x!
        x.postln;  // Prints 2
    };
    
    x.postln;  // Prints 1
};
```

### Common Pitfalls

1. **Late var in conditionals:**
   ```supercollider
   // ❌ WRONG
   if (test, {
       var result = doSomething();
   }, {
       var result = doOtherThing();  // Different scope!
   });
   result.postln;  // ERROR: result not in scope
   
   // ✅ RIGHT
   var result;
   if (test, {
       result = doSomething();
   }, {
       result = doOtherThing();
   });
   result.postln;  // OK
   ```

2. **Late var in loops:**
   ```supercollider
   // ❌ WRONG
   array.do({ |item|
       var processed = transform(item);
       var result = collect(processed);  // ERROR if result used later
   });
   
   // ✅ RIGHT
   var results = [];
   array.do({ |item|
       var processed = transform(item);
       results = results.add(processed);
   });
   ```

3. **Mixed declarations and code:**
   ```supercollider
   // ❌ WRONG
   {
       var a = 1;
       a.postln;
       var b = 2;  // ERROR: code before var
   }
   
   // ✅ RIGHT
   {
       var a = 1, b = 2;
       a.postln;
       b.postln;
   }
   ```

## nn.ar TorchScript Model Usage

### Loading Models

```supercollider
// Load a TorchScript model
~model = NN("/path/to/model.ts");

// Verify it loaded
~model.notNil;  // should be true
```

### Running Inference

```supercollider
// In a SynthDef
SynthDef(\example, { |controlBusNum, audioBusNum|
    var controls, audio;
    
    // Read control input (e.g., 4 channels)
    controls = In.kr(controlBusNum, 4);
    
    // Run through model
    audio = ~model.ar(controls);
    
    // Output
    Out.ar(audioBusNum, audio);
}).play([\controlBusNum, bus.index, \audioBusNum, audioBus.index]);
```

### Control Channel Layout

For Forest DDSP (4 channels @ 100 Hz):
| Channel | Name | Range | Description |
|---------|------|-------|-------------|
| 0 | `sensor` | 0–1 | Intensity proxy |
| 1 | `touch_time` | 0–∞ | Cumulative touch time |
| 2 | `touch_raw` | 0–1 | Raw touch value |
| 3 | `note_hz` | 0–∞ | F0 override (0 = default) |

## Debugging Tips

### Parse Errors

If you get `ERROR: syntax error, unexpected VAR`:
1. Check that all `var` declarations are at the top of their function block
2. Look for `var` after any executable code (even one line)
3. Move all `var` declarations to the very beginning

### Runtime Errors

```supercollider
// Check if model loaded
~model.notNil;

// Check server status
Server.local.isRunning;

// Check sample rate
Server.local.sampleRate;  // should match model (e.g., 48000)

// Check bus values
bus.get;  // Get current bus value
```

### Audio Debugging

```supercollider
// Measure audio level
var level = oscillography(server, audioBus, 0.1);
level.postln;  // Should be > 0.001 for audible output

// Scope the output
{ ScopeOut.ar(~model.ar(controls), 512) }.play;
```

## Resources

- [SuperCollider Language Guide](https://doc.sccode.org/Guides/Language-Guide.html)
- [Functions and Scope](https://doc.sccode.org/Reference/Functions.html)
- [nn.ar Documentation](https://github.com/RedPitaya/nn.ar)
