#!/usr/bin/env python3
"""Explicit serial transport; no discovery, retries, or shutdown commands.

Command out (adapter ESP -> CAN 0x740 -> dbw_esp_full):
    'steer_deg speed_mph pedal mode\n'      steer deg are STEERING-WHEEL deg, + = RIGHT.

Telemetry back (dbw_esp_full 0x741 -> adapter -> USB), ~20 Hz, one ASCII line:
    'T,<ms>,<angle_deg>,<mph>,<engaged>,<setpoint_deg>,<blinkL>,<blinkR>'
poll() parses it so the caller can compare COMMANDED against MEASURED. Without this the
bridge is blind: dbw_esp_full only actuates longitudinally while CAN 0x284 wheel-speed is
fresh (300 ms), so a stale 0x284 leaves the car stationary under a nonzero speed command
with nothing in the command path to show it.
"""
import math
import os
from pathlib import Path
import time
import serial


def _num(x):
    """A field that may be empty. Empty = UNKNOWN, kept as None rather than 0."""
    x=x.strip()
    if not x:return None
    try:return float(x)
    except ValueError:return None


SPEED_SANITY_MPH=120.   # garbage filter, NOT a speed cap: the same bound the telemetry
                        # parser uses. The wire is an ASCII float over a CAN frame that
                        # carries mph*100 in a uint16, so it accepts ~655 mph.


class DBW:
    def __init__(self, port, baud=115200, settle=2.0):
        if not port or not Path(port).exists():
            raise ValueError('provide an existing explicit DBW device path')
        identities=[str(port)]
        for link in Path('/dev/serial/by-id').glob('*'):
            if os.path.realpath(link)==os.path.realpath(port):identities.append(str(link))
        if any(word in ' '.join(identities).lower() for word in ('septentrio','ublox','u-blox','xsens')):
            raise ValueError('refusing GPS/IMU serial device')
        resolved=os.path.realpath(port)
        for process in Path('/proc').glob('[0-9]*'):
            if int(process.name)==os.getpid():continue
            try:
                for descriptor in (process/'fd').glob('*'):
                    if os.path.realpath(descriptor)==resolved:
                        raise ValueError(f'adapter already open by PID {process.name}')
            except (PermissionError,FileNotFoundError,ProcessLookupError):pass
        self.port=str(port)
        self.ser=serial.Serial(port=None,baudrate=baud,timeout=0,write_timeout=.02,exclusive=True)
        self.ser.dtr=False
        self.ser.rts=False
        self.ser.port=self.port
        self.ser.open()
        time.sleep(settle)
        self.last_deg=0.
        self.last_mode=0
        self.moving=False
        self.failed=False
        self._rx=''
        self.meas_deg=None
        self.meas_mph=None
        self.steer_out=self.fw_pedal=self.steer_err=None
        self.fw_sp_deg=None
        self.engaged=False
        self.meas_mono=None
        self.telem_lines=0
        self.telem_bad=0

    def _send(self,line,deadline_mono):
        if self.failed or self.ser is None or time.monotonic()>=deadline_mono:return False
        try:
            self.ser.write_timeout=min(.02,max(.001,deadline_mono-time.monotonic()))
            count=self.ser.write(line)
            if count!=len(line) or time.monotonic()>=deadline_mono:
                raise OSError('partial or expired serial write')
            return True
        except (serial.SerialException,OSError):
            self.failed=True
            self.close()
            return False

    def command(self,deg,speed_mph=0.,pedal=0.,mode=0,deadline_mono=None):
        if (any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v)
                for v in (deg,speed_mph,pedal)) or type(mode) is not int or mode not in (0,1)):
            raise ValueError('invalid serial command')
        if abs(deg)>640 or not 0<=speed_mph<=SPEED_SANITY_MPH or abs(pedal)>1:
            raise ValueError('serial command exceeds software bounds')
        if (mode==0 and pedal!=0) or (mode==1 and speed_mph!=0):
            raise ValueError('mixed longitudinal command modes')
        deadline_mono=time.monotonic()+.02 if deadline_mono is None else deadline_mono
        if not math.isfinite(deadline_mono):raise ValueError('invalid write deadline')
        line=f'{deg:.2f} {speed_mph:.2f} {pedal:.4f} {mode}\n'.encode('ascii')
        if not self._send(line,deadline_mono):return False
        self.last_deg,self.last_mode=deg,mode
        self.moving |= speed_mph>0 or pedal>0
        return True

    def drain(self):
        """Complete lines only; a partially received line is held for the next call."""
        if self.failed or self.ser is None:return ''
        try:self._rx+=self.ser.read(4096).decode('ascii',errors='replace')
        except (serial.SerialException,OSError):
            self.failed=True
            self.close()
            return ''
        done,_,self._rx=self._rx.rpartition('\n')
        self._rx=self._rx[-512:]
        return done

    def poll(self,now_mono=None):
        """Parse any pending 0x741 telemetry; keep the newest. Returns meas_age()."""
        now=time.monotonic() if now_mono is None else now_mono
        for line in self.drain().splitlines():
            parts=line.strip().split(',')
            if len(parts)<6 or parts[0]!='T':continue
            self.telem_lines+=1
            try:
                deg,mph,setpoint=float(parts[2]),float(parts[3]),float(parts[5])
                engaged=parts[4].strip()
            except ValueError:
                self.telem_bad+=1
                continue
            if engaged not in ('0','1') or not all(math.isfinite(v) for v in (deg,mph,setpoint)):
                self.telem_bad+=1
                continue
            if abs(deg)>720 or not -5<=mph<=120 or abs(setpoint)>720:
                self.telem_bad+=1          # implausible: do not let it drive a safety decision
                continue
            self.meas_deg,self.meas_mph,self.fw_sp_deg=deg,mph,setpoint
            # Fields 10-12 come from the board's 0x742 AUX frame (appended by adapter_esp, or
            # printed directly by dbw_esp_direct). They are what the board is ASKING FOR -- the
            # steering DAC output = torque asked of the EPS, the pedal the firmware applied, and
            # the error its steering loop is working on. 0x741 cannot carry them; its 8 bytes are
            # full. EMPTY means the AUX frame did not pair with this line's counter, so it stays
            # None: a 0 would read as "no torque asked for", a different claim entirely.
            self.steer_out=_num(parts[10]) if len(parts)>10 else None
            self.fw_pedal=_num(parts[11]) if len(parts)>11 else None
            self.steer_err=_num(parts[12]) if len(parts)>12 else None
            self.engaged=engaged=='1'
            self.meas_mono=now
        return self.meas_age(now)

    def meas_age(self,now_mono=None):
        """Seconds since the last accepted telemetry line (inf if none yet)."""
        if self.meas_mono is None:return float('inf')
        return (time.monotonic() if now_mono is None else now_mono)-self.meas_mono

    def telemetry(self):
        return dict(meas_deg=self.meas_deg,meas_mph=self.meas_mph,fw_setpoint_deg=self.fw_sp_deg,
                    steer_out=self.steer_out,fw_pedal=self.fw_pedal,steer_err=self.steer_err,
                    firmware_engaged=self.engaged,age_s=None if self.meas_mono is None else round(self.meas_age(),4),
                    lines=self.telem_lines,rejected=self.telem_bad)

    def close(self):
        # A never-engaged bridge must not emit steering/brake commands on exit.
        if self.ser is not None:
            try:self.ser.close()
            except (serial.SerialException,OSError):pass
            self.ser=None
