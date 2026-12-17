`timescale 1ns/1ps

// Self-checking testbench for uart.sv
//   Test 1: TX alone   - the testbench decodes tx_out bit by bit
//   Test 2: RX alone   - the testbench drives rx_in with exact frames (+ one glitch)
//   Test 3: loopback   - tx_out wired to rx_in, bytes sent back to back
// Run:  iverilog -g2012 -o uart_tb uart.sv uart_tb.sv && vvp uart_tb
// Wave: gtkwave uart_tb.vcd

module tb_uart;

    localparam int CPB        = 8;      // clocks per bit: small so the simulation is fast
                                        // (an off-by-one in bit timing = 12.5% error -> clearly caught)
    localparam real CLK_PERIOD = 37.0;  // ~27 MHz, like the Tang Nano 20K

    // ---------------- DUT signals ----------------
    logic       clk = 0;
    logic       rst = 1;
    logic       rx_in;
    logic [7:0] data_in = 8'h00;
    logic       tx_start = 0;
    logic       tx_out;
    logic [7:0] data_out;
    logic       rx_valid;
    logic       tx_busy;

    // rx_in comes either from the testbench (tests 1, 2) or from tx_out (test 3)
    logic loopback = 0;
    logic rx_drive = 1;                 // UART line idles high
    assign rx_in = loopback ? tx_out : rx_drive;

    uart #(.CLOCKS_PER_BIT(CPB)) dut (
        .rx_in(rx_in), .clk(clk), .rst(rst),
        .data_in(data_in), .tx_start(tx_start),
        .tx_out(tx_out), .data_out(data_out),
        .rx_valid(rx_valid), .tx_busy(tx_busy)
    );

    always #(CLK_PERIOD/2) clk = ~clk;

    // ---------------- bookkeeping ----------------
    int errors = 0;

    // expected bytes for the receiver, checked on every rx_valid pulse
    logic [7:0] exp_bytes [0:15];
    int exp_n    = 0;
    int rx_count = 0;

    always @(posedge clk) begin
        if (rx_valid) begin
            if (rx_count >= exp_n) begin
                $display("  ERROR: unexpected rx_valid, data_out = 0x%02h", data_out);
                errors++;
            end else if (data_out !== exp_bytes[rx_count]) begin
                $display("  ERROR: RX byte %0d = 0x%02h, expected 0x%02h",
                         rx_count, data_out, exp_bytes[rx_count]);
                errors++;
            end else begin
                $display("  RX byte %0d = 0x%02h  ok", rx_count, data_out);
            end
            rx_count++;
        end
    end

    // ---------------- tasks ----------------

    // start one transmission: wait until the transmitter is free, pulse tx_start for one clock
    task automatic send_byte(input logic [7:0] b);
        @(posedge clk);
        while (tx_busy) @(posedge clk);
        data_in  <= b;
        tx_start <= 1;
        @(posedge clk);
        tx_start <= 0;
    endtask

    // decode one frame from tx_out: wait for the start bit, then sample in the middle of every bit
    task automatic read_tx(output logic [7:0] b, output logic frame_ok);
        frame_ok = 1;
        @(negedge tx_out);                              // start bit begins
        repeat (CPB/2) @(posedge clk);                  // middle of the start bit
        if (tx_out !== 1'b0) frame_ok = 0;
        for (int i = 0; i < 8; i++) begin
            repeat (CPB) @(posedge clk);                // middle of data bit i (LSB first)
            b[i] = tx_out;
        end
        repeat (CPB) @(posedge clk);                    // middle of the stop bit
        if (tx_out !== 1'b1) frame_ok = 0;
    endtask

    // drive one perfectly timed frame onto rx_in
    task automatic drive_rx(input logic [7:0] b);
        rx_drive <= 0;                                  // start bit  ( <= avoids a race with the DUT )
        repeat (CPB) @(posedge clk);
        for (int i = 0; i < 8; i++) begin               // data, LSB first
            rx_drive <= b[i];
            repeat (CPB) @(posedge clk);
        end
        rx_drive <= 1;                                  // stop bit
        repeat (CPB) @(posedge clk);
    endtask

    // ---------------- test sequence ----------------
    logic [7:0] patterns [0:7];
    logic [7:0] got;
    logic       frame_ok;

    initial begin
        $dumpfile("uart_tb.vcd");
        $dumpvars(0, uart_tb);

        patterns[0] = 8'h00; patterns[1] = 8'hFF; patterns[2] = 8'hA5; patterns[3] = 8'h3C;
        patterns[4] = 8'h01; patterns[5] = 8'h80; patterns[6] = 8'h55; patterns[7] = 8'hAA;

        repeat (5) @(posedge clk);
        rst = 0;
        repeat (5) @(posedge clk);

        if (tx_out !== 1'b1) begin
            $display("ERROR: tx_out is not idle-high after reset");
            errors++;
        end

        // ---------- Test 1: TX alone ----------
        $display("Test 1: TX (testbench decodes tx_out)");
        loopback = 0; rx_drive = 1; exp_n = 0; rx_count = 0;   // RX sees an idle line
        for (int k = 0; k < 8; k++) begin
            fork
                send_byte(patterns[k]);
                read_tx(got, frame_ok);
            join
            if (!frame_ok || got !== patterns[k]) begin
                $display("  ERROR: TX sent 0x%02h, line carried 0x%02h (frame_ok=%0b)",
                         patterns[k], got, frame_ok);
                errors++;
            end else begin
                $display("  TX 0x%02h  ok", patterns[k]);
            end
            while (tx_busy) @(posedge clk);
        end

        // ---------- Test 2: RX alone (+ a glitch that must be ignored) ----------
        $display("Test 2: RX (testbench drives rx_in)");
        loopback = 0; rx_count = 0; exp_n = 8;
        for (int k = 0; k < 8; k++) exp_bytes[k] = patterns[k];

        rx_drive <= 0;                                  // glitch: 2 clocks low, shorter than half a bit
        repeat (2) @(posedge clk);
        rx_drive <= 1;
        repeat (3 * CPB) @(posedge clk);                // RX must go back to IDLE, no rx_valid

        for (int k = 0; k < 8; k++) drive_rx(patterns[k]);
        repeat (2 * CPB) @(posedge clk);
        if (rx_count != exp_n) begin
            $display("  ERROR: RX gave %0d bytes, expected %0d", rx_count, exp_n);
            errors++;
        end

        // ---------- Test 3: loopback, back to back ----------
        $display("Test 3: loopback (tx_out -> rx_in), back to back");
        rx_count = 0; exp_n = 8;
        loopback = 1;
        repeat (2 * CPB) @(posedge clk);
        for (int k = 0; k < 8; k++) send_byte(patterns[k]);
        while (tx_busy) @(posedge clk);
        repeat (3 * CPB) @(posedge clk);
        if (rx_count != exp_n) begin
            $display("  ERROR: loopback gave %0d bytes, expected %0d", rx_count, exp_n);
            errors++;
        end

        // ---------- result ----------
        if (errors == 0) $display("\nPASS: all UART tests passed");
        else             $display("\nFAIL: %0d error(s)", errors);
        $finish;
    end

    // watchdog: stop if something hangs (e.g. a state machine stuck in one state)
    initial begin
        #(CLK_PERIOD * CPB * 12 * 100);
        $display("FAIL: timeout - simulation did not finish");
        $finish;
    end

endmodule
