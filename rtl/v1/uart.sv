module uart#(
    parameter integer CLOCKS_PER_BIT = 234
)(
    input logic rx_in,
    input logic clk,
    input logic rst,
    input logic[7:0] data_in,
    input logic tx_start,
    output logic tx_out,
    output logic[7:0] data_out,
    output logic rx_valid,
    output logic tx_busy
);
    logic [7:0] shift_reg;

    typedef enum logic [1:0] {
        IDLE = 2'b00,
        START    = 2'b01,
        DATA   = 2'b10,
        STOP  = 2'b11
    } state_t;

    state_t current_state, next_state;
    reg [$clog2(CLOCKS_PER_BIT + 1) - 1:0] clk_cnt;
    reg [2:0] bit_idx;

    always_ff @(posedge clk or posedge rst) begin
        if (rst) begin
            current_state <= IDLE;
        end else begin
            current_state <= next_state;
        end
    end

    always_comb begin : TX_COMB
        next_state = current_state;
        tx_busy = (current_state != IDLE);
        tx_out = 1;

        unique case (current_state)
            IDLE: begin
                tx_out = 1;
                tx_busy = 0;
                if (tx_start) begin
                    tx_busy = 1;
                    next_state = START;
                end
            end

            START: begin
                tx_out = 0;
                if (clk_cnt == CLOCKS_PER_BIT - 1) begin
                    next_state = DATA;
                end
            end

            DATA: begin
                tx_out = shift_reg[0];
                if(clk_cnt == CLOCKS_PER_BIT - 1) begin
                    if(bit_idx == 3'b111) begin
                        next_state = STOP;
                    end
                end
            end

            STOP: begin
                tx_out = 1;
                if (clk_cnt == CLOCKS_PER_BIT - 1) begin
                    next_state = IDLE;
                    tx_busy = 0;
                end
            end
        endcase
    end

    always_ff @(posedge clk or posedge rst) begin : TX
        if (rst) begin
            shift_reg <= 'b0;
            bit_idx <= 0;
            clk_cnt <= 0;
        end else begin
            unique case (current_state)
                IDLE: begin
                    if(tx_start) begin
                        shift_reg <= data_in;
                        clk_cnt <= 'b0;
                    end
                end

                START: begin
                    if (clk_cnt == CLOCKS_PER_BIT - 1) begin
                        clk_cnt <= 'b0;
                        bit_idx <= 'b0;
                    end else begin
                        clk_cnt <= clk_cnt + 1;
                    end
                end

                DATA: begin
                    if (clk_cnt == CLOCKS_PER_BIT - 1) begin
                        if (bit_idx == 3'b111) begin
                            clk_cnt <= 0;
                        end
                        shift_reg <= {1'b0, shift_reg[7:1]};
                        bit_idx <= bit_idx + 1;
                        clk_cnt <= 0;
                    end else begin
                        clk_cnt <= clk_cnt + 1;
                    end
                end

                STOP: begin
                    if (clk_cnt == CLOCKS_PER_BIT - 1) begin
                        clk_cnt <= 'b0;
                    end else begin
                        clk_cnt <= clk_cnt + 1;
                    end
                end
            endcase
        end
    end

    logic rx_sync1, rx_sync2;
    state_t rx_current_state, rx_next_state;
    reg [$clog2(CLOCKS_PER_BIT + 1) - 1:0] rx_clk_cnt;
    reg [7:0] rx_shift_reg;
    reg [2:0] rx_bit_idx;

    always_ff @(posedge clk or posedge rst) begin
        if (rst) begin
            rx_sync1 <= 1;
            rx_sync2 <= 1;
        end else begin
            rx_sync1 <= rx_in;
            rx_sync2 <= rx_sync1;
        end
    end

    always_ff @(posedge clk or posedge rst) begin
        if (rst) begin
            rx_current_state <= IDLE;
        end else begin
            rx_current_state <= rx_next_state;
        end
    end

    always_comb begin : RX_COMB
        rx_next_state = rx_current_state;

        unique case (rx_current_state)
            IDLE: begin
                if (rx_sync2 == 0) begin
                    rx_next_state = START;
                end
            end

            START: begin
                if(rx_clk_cnt == (CLOCKS_PER_BIT / 2) - 1) begin
                    if (rx_sync2 == 0) begin
                        rx_next_state = DATA;
                    end else begin
                        rx_next_state = IDLE;
                    end
                end
            end

            DATA: begin
                if(rx_bit_idx == 3'b111 && rx_clk_cnt == CLOCKS_PER_BIT - 1) begin
                    rx_next_state = STOP;
                end
            end

            STOP: begin
                if(rx_clk_cnt == CLOCKS_PER_BIT) begin
                    rx_next_state = IDLE;
                end
            end
        endcase
    end

    always_ff @(posedge clk or posedge rst) begin :RX
        if (rst) begin
            rx_shift_reg <= 'b0;
            rx_valid <= 0;
            rx_bit_idx <= 0;
            rx_clk_cnt <= 0;
            data_out <= 'b0;
        end else begin
            unique case (rx_current_state)
                IDLE: begin
                    if (rx_sync2 == 0) begin
                        rx_clk_cnt <= 0;
                    end
                end

                START: begin
                    if(rx_clk_cnt == (CLOCKS_PER_BIT / 2) - 1) begin
                        if (rx_sync2 == 0) begin
                            rx_clk_cnt <= 0;
                            rx_bit_idx <= 0;
                            rx_valid <= 0;
                        end
                    end else begin
                        rx_clk_cnt <= rx_clk_cnt + 1;
                    end
                end

                DATA: begin
                    if (rx_clk_cnt == CLOCKS_PER_BIT - 1) begin
                        if (rx_bit_idx == 3'b111) begin
                            rx_bit_idx <= 0;
                            rx_clk_cnt <= 0;
                        end
                        rx_clk_cnt <= 0;
                        rx_shift_reg <= {rx_sync2, rx_shift_reg[7:1]};
                        rx_bit_idx <= rx_bit_idx + 1;
                    end else begin
                        rx_clk_cnt <= rx_clk_cnt + 1;
                    end
                end

                STOP: begin
                    if(rx_clk_cnt == CLOCKS_PER_BIT - 1) begin
                        if (rx_sync2 == 1) begin
                            data_out <= rx_shift_reg;
                            rx_valid <= 1;
                        end
                        rx_clk_cnt <= rx_clk_cnt + 1;
                    end else if (rx_clk_cnt == CLOCKS_PER_BIT) begin
                        rx_valid <= 0;
                    end else begin
                        rx_clk_cnt <= rx_clk_cnt + 1;
                    end
                end
            endcase
        end
    end

endmodule
